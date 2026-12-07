
import torch
import os
import json
import torch.nn as nn
from inspect_task_models import MODEL_IDS, TEXTS,load_saved_caches,inspect_models
import math
from transformers.cache_utils import DynamicCache
from transformers import AutoTokenizer

cache_dir = "./caches"
model_caches, model_dimensions = load_saved_caches(cache_dir)

# Compare tokenization behavior of models across all sentences in TEXTS
for model_id in MODEL_IDS:
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # inspect the "Beginning of Sequence" token and its ID
    print("BOS token:", tokenizer.bos_token)
    print("BOS token ID:", tokenizer.bos_token_id)

    for i, text in enumerate(TEXTS):
        without_special = tokenizer(
            text, add_special_tokens=False
        )["input_ids"]

        # inspect the tokenization with and without special tokens

        with_special = tokenizer(
            text, add_special_tokens=True
        )["input_ids"]

        print(f"\nSentence {i + 1}")
        print("Without special tokens:", len(without_special))
        print("With special tokens:", len(with_special))
        print("Extra token at beginning:", with_special[0])
        print("Remaining tokens match:", with_special[1:] == without_special)

def get_model_dimensions(model_dimensions, source_id, target_id):

    source = model_dimensions[source_id]
    target = model_dimensions[target_id]
    return {
        "source_layers": source["layers"],
        "target_layers": target["layers"],
        "source_heads": source["kv_heads"],
        "target_heads": target["kv_heads"],
        "source_head_dim": source["head_dim"],
        "target_head_dim": target["head_dim"],
    }



# head & head dimension adaptation (in each layer)
# head-wise projection
class KVLayerAdapter(nn.Module):

    def __init__(self, source_heads, target_heads, source_head_dim, target_head_dim):
        super().__init__()

        self.key_head_proj = nn.Linear(source_heads, target_heads)
        self.value_head_proj = nn.Linear(source_heads, target_heads)

        self.key_dim_proj = nn.Linear(source_head_dim, target_head_dim)
        self.value_dim_proj = nn.Linear(source_head_dim, target_head_dim)

    def forward(self, key, value):
        # Input: [batch, source_heads, sequence, head_dim]

        key = key.permute(0, 2, 3, 1)       # [B, S, D_source, H_source]
        value = value.permute(0, 2, 3, 1)

        key = self.key_head_proj(key)            # [B, S, D_source, H_target]
        value = self.value_head_proj(value)

        # Put head dimension last for nn.Linear
        key = key.permute(0, 1, 3, 2)       # [B, S ,H_target, D_source]
        value = value.permute(0, 1, 3, 2)

        # Adapt the head dimension
        key = self.key_dim_proj(key)
        value = self.value_dim_proj(value)

        # Return to cache layout
        # [B, S, H_target, D_target] -> [B, H_target, S, D_target]
        key = key.permute(0, 2, 1, 3)
        value = value.permute(0, 2, 1, 3)

        return key, value

# Token relationships
# to find which source tokens overlap with each target token and calculate their overlap weights.
def align_tokens(source_offsets, target_offsets):
    """ Its output is a list of lists(mapping),
        where each inner list contains tuples of (source_token_index, overlap_weight)
        for the corresponding target token. e.g. [[(0, 0.5), (1, 0.5)]] means target token
        correesponds to source tokens 0 and 1 with weights 0.5 each."""

    alignment = []

    for target_start, target_end in target_offsets:
        matching_source_tokens = []

        for source_index, (source_start, source_end) in enumerate(source_offsets):
            overlap = max(
                0,
                min(target_end, source_end) - max(target_start, source_start)
            )

            if overlap > 0:
                matching_source_tokens.append((source_index, overlap))

        alignment.append(matching_source_tokens)

    return alignment

# How to apply those token relationships
# apply token alignment output to the actual keys and values in the source cache
def align_cache_tokens(source_cache, source_offsets, target_offsets):
    """ find the corresponding source cache positions.
        retrieve their key and value vectors.
        computes waighted average
        create new key and value tensors with the target sequence lenghth."""

    alignment = align_tokens(source_offsets, target_offsets)
    aligned_cache = []

    for key, value in source_cache:
        aligned_key = key.new_zeros(
            key.shape[0], key.shape[1], len(target_offsets), key.shape[3]
        )
        aligned_value = value.new_zeros(
            value.shape[0], value.shape[1], len(target_offsets), value.shape[3]
        )

        for target_index, matches in enumerate(alignment):
            total_overlap = sum(weight for _, weight in matches)

            if total_overlap == 0:
                raise ValueError(
                    f"No token alignment for target token {target_index}"
                )

            for source_index, weight in matches:
                aligned_key[:, :, target_index, :] += (
                    key[:, :, source_index, :] * weight / total_overlap
                )
                aligned_value[:, :, target_index, :] += (
                    value[:, :, source_index, :] * weight / total_overlap
                )

        aligned_cache.append((aligned_key, aligned_value))

    return aligned_cache

# Handle leading special BOS tokens and align caches for adaptation
def remove_leading_special_tokens(cache, offsets):
    cache_length = cache[0][0].shape[2]
    extra_tokens = cache_length - len(offsets)

    if extra_tokens < 0 or extra_tokens > 1:
        raise ValueError(
            f"Unexpected cache/offset mismatch: "
            f"{cache_length} vs {len(offsets)}"
        )

    if extra_tokens == 1:
        cache = [
            (key[:, :, 1:, :], value[:, :, 1:, :])
            for key, value in cache
        ]

    return cache

def prepare_cache_pair(
    source_cache, target_cache,
    source_offsets, target_offsets
):
    source_cache = remove_leading_special_tokens(
        source_cache, source_offsets
    )

    target_cache = remove_leading_special_tokens(
        target_cache, target_offsets
    )

    aligned_source_cache = align_cache_tokens(
        source_cache, source_offsets, target_offsets
    )

    return aligned_source_cache, target_cache


# Layer mapping and Interpolation
def adapt_cache(source_cache, dimensions, adapter):

    source_layers = dimensions["source_layers"]
    target_layers = dimensions["target_layers"]

    # Proportional layer mapping
    # create one output for each target layer so: target to source mapping
    """ Make layer_map represent the continuous source-layer position
        for every target layer.We won't round it to an integer, because
        interpolation needs the two neighboring source layers"""

    layer_map = [
    target_layer * (source_layers - 1) / (target_layers - 1)
    if target_layers > 1 else 0
    for target_layer in range(target_layers)
    ]

    """ One adapted KV representation for every target layer.
    - find the corresponding Source layer position
    - interpolate the source tensors
    - adapt the tensors for target """

    adapted_cache = []
    for source_layer_position in layer_map:

        lower = math.floor(source_layer_position)
        upper = math.ceil(source_layer_position)
        alpha = source_layer_position - lower

        K_lower, V_lower = source_cache[lower]

        if lower == upper:
            K_source, V_source = K_lower, V_lower
        else:
            K_upper, V_upper = source_cache[upper]

            K_source = (1 - alpha) * K_lower + alpha * K_upper
            V_source = (1 - alpha) * V_lower + alpha * V_upper

        K_target, V_target = adapter(
            K_source.float(),
            V_source.float()
        )

        adapted_cache.append((K_target, V_target))

    return adapted_cache


def train_adapter(
    adapter, training_pairs, dimensions,
    epochs=10, lr=1e-3
):
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    epoch_losses = []
    for epoch in range(epochs):
        sentence_losses = []

        for source_cache, target_cache in training_pairs:
            adapted_cache = adapt_cache(
                source_cache, dimensions, adapter
            )

            loss = sum(
                loss_fn(k.float(), tk.float()) +
                loss_fn(v.float(), tv.float())
                for (k, v), (tk, tv)
                in zip(adapted_cache, target_cache)
            )

            sentence_losses.append(loss)

        total_loss = torch.stack(sentence_losses).mean()
        epoch_losses.append(total_loss.item())

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        print(f"Epoch {epoch + 1}: loss = {total_loss.item():.4f}")

    return epoch_losses


# ADAPTER CREATION
# automatic adapter creation (model-specific adapters)
adapters = {}

for source_id in MODEL_IDS:
    for target_id in MODEL_IDS:

        if source_id == target_id:
            continue

        dimensions = get_model_dimensions(
            model_dimensions, source_id, target_id
        )

        adapters[(source_id, target_id)] = KVLayerAdapter(
            dimensions["source_heads"],
            dimensions["target_heads"],
            dimensions["source_head_dim"],
            dimensions["target_head_dim"]
        )

print("Created adapters:", len(adapters))

# TOKENIZATION AND TOKEN OFFSETS
results = inspect_models(load_weights=False)


# TRAINING
prepared_pairs = {}
training_results = {}

for source_id in MODEL_IDS:
    for target_id in MODEL_IDS:

        if source_id == target_id:
            continue

        dimensions = get_model_dimensions(
            model_dimensions, source_id, target_id
        )

        training_pairs = []

        for i in range(len(TEXTS)):
            source_offsets = results[source_id]["tokenized_texts"][i]["offsets"]
            target_offsets = results[target_id]["tokenized_texts"][i]["offsets"]

            source_cache, target_cache = prepare_cache_pair(
                model_caches[source_id][i],
                model_caches[target_id][i],
                source_offsets,
                target_offsets
            )

            training_pairs.append((source_cache, target_cache))

        prepared_pairs[(source_id, target_id)] = training_pairs

        print(f"\nTraining: {source_id} -> {target_id}")
        print("Training examples:", len(training_pairs))

        losses = train_adapter(
            adapters[(source_id, target_id)],
            training_pairs,
            dimensions
        )

        training_results[f"{source_id} -> {target_id}"] = losses


# ADAPTER APPLICATION AND VERIFICATION

verification_results = {}

for (source_id, target_id), adapter in adapters.items():

    dimensions = get_model_dimensions(
        model_dimensions, source_id, target_id
    )

    pair_name = f"{source_id} -> {target_id}"
    verification_results[pair_name] = []

    print(f"\n{pair_name}")

    for i, (source_cache, target_cache) in enumerate(
        prepared_pairs[(source_id, target_id)]
    ):
        adapted_cache = adapt_cache(
            source_cache, dimensions, adapter
        )

        assert len(adapted_cache) == dimensions["target_layers"]
        assert adapted_cache[0][0].shape == target_cache[0][0].shape

        result = {
            "sentence": i + 1,
            "layers": len(adapted_cache),
            "first_key_shape": list(adapted_cache[0][0].shape),
            "verified": True
        }

        verification_results[pair_name].append(result)

        print(
            f"Sentence {i + 1}: "
            f"Layers = {len(adapted_cache)}, "
            f"First key shape = {adapted_cache[0][0].shape}"
        )

# SAVE TRAINING RESULTS TO JSON FILE
os.makedirs("results", exist_ok=True)

with open("results/training_results.json", "w") as f:
    json.dump({
        "training_losses": training_results,
        "verification": verification_results
    }, f, indent=4)

print("Training and verification results saved.")

