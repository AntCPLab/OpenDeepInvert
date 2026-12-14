"""
Standalone script: extract attention scores from llama3-8b for 5 prompts,
then test whether a random head permutation can be recovered from the
attention value distribution.

Key idea: the first few tokens (chat-template prefix) are identical across
all prompts. Each head's attention pattern on these shared tokens forms a
unique "fingerprint" that survives permutation — by matching fingerprints
between the original and shuffled attention, we can recover the permutation.
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"

prompts = [
    "What is the capital of France?",
    "Explain gradient descent in one sentence.",
    "Write a haiku about the ocean.",
    "What are the symptoms of diabetes?",
    "Summarize the plot of Romeo and Juliet.",
]


def find_shared_prefix_len(input_ids: torch.Tensor) -> int:
    """Find the length of the longest common prefix across all rows."""
    n = input_ids.shape[1]
    for j in range(n):
        if not torch.all(input_ids[:, j] == input_ids[0, j]):
            return j
    return n


def compute_fingerprints(attn: torch.Tensor, prefix_len: int) -> torch.Tensor:
    """
    Compute a fingerprint for each head using the shared-prefix attention block.

    :param attn: [B, H, L, L]
    :param prefix_len: number of shared prefix tokens
    :return: [H, D] where D = B * prefix_len * prefix_len
    """
    prefix_block = attn[:, :, :prefix_len, :prefix_len]  # [B, H, P, P]
    B, H, P, _ = prefix_block.shape
    # Flatten each head's prefix block across all samples: [H, B*P*P]
    return prefix_block.permute(1, 0, 2, 3).reshape(H, -1)


def recover_permutation(orig_fp: torch.Tensor, shuf_fp: torch.Tensor) -> torch.Tensor:
    """
    Given original fingerprints [H, D] and shuffled fingerprints [H, D],
    recover the permutation.

    For shuffled position i, find original head j with minimum L2 distance.

    :return: recovered_pi of shape [H], where recovered_pi[i] = j means
             shuffled position i maps to original head j.
    """
    cost = torch.cdist(shuf_fp, orig_fp)  # [H, H], cost[i, j] = distance
    if HAS_SCIPY:
        row_ind, col_ind = linear_sum_assignment(cost.numpy())
        return torch.tensor(col_ind, dtype=torch.long)
    else:
        # Greedy fallback
        cost_np = cost.numpy().copy()
        recovered = []
        for _ in range(cost_np.shape[0]):
            i, j = np.unravel_index(cost_np.argmin(), cost_np.shape)
            recovered.append(j)
            cost_np[i, :] = 1e10
            cost_np[:, j] = 1e10
        return torch.tensor(recovered, dtype=torch.long)


def apply_noise(attn: torch.Tensor, noise_level: float, seed: int) -> torch.Tensor:
    """
    Add Gaussian noise to attention scores, then clip & renormalize.

    :param attn: [B, H, L, L]
    :param noise_level: relative noise std = noise_level * attn.std()
    :param seed: random seed
    :return: noised attention with same shape, rows still sum to 1
    """
    if noise_level <= 0:
        return attn
    noise_std = noise_level * attn.std().item()
    gen = torch.Generator().manual_seed(seed + 777)
    noise = torch.randn(attn.shape, generator=gen) * noise_std
    noised = (attn + noise).clamp(min=0)
    noised = noised / noised.sum(dim=-1, keepdim=True)
    return noised


def run_experiment_for_layer(
    attn: torch.Tensor,
    prefix_len: int,
    layer_id: int,
    seed: int = 42,
    noise_level: float = 0.0,
    verbose: bool = True,
):
    """
    Run the permutation-recovery experiment for a single layer's attention.

    :param attn: [B, H, L, L] attention tensor
    :param prefix_len: shared prefix length
    :param layer_id: layer index (for printing)
    :param seed: random seed for permutation
    :param noise_level: relative noise std added after permutation (0 = no noise)
    :param verbose: print detailed info
    """
    B, H, L, _ = attn.shape
    noise_tag = f"  |  noise={noise_level:.4f}" if noise_level > 0 else ""
    if verbose:
        print(f"\n{'='*60}")
        print(f"Layer {layer_id}  |  attn shape: {attn.shape}  |  prefix_len: {prefix_len}{noise_tag}")
        print(f"{'='*60}")

    # 1. Compute original fingerprints
    orig_fp = compute_fingerprints(attn, prefix_len)  # [H, D]
    if verbose:
        print(f"Fingerprint dim: {orig_fp.shape[1]} (= {B} x {prefix_len} x {prefix_len})")

    # 2. Generate random permutation and apply
    torch.manual_seed(seed)
    pi = torch.randperm(H)
    if verbose:
        print(f"True permutation pi:\n  {pi.tolist()}")

    shuffled_attn = attn[:, pi, :, :]  # [B, H, L, L]

    # 2b. Add noise to the shuffled attention
    if noise_level > 0:
        shuffled_attn = apply_noise(shuffled_attn, noise_level, seed)

    # 3. Compute shuffled fingerprints
    shuf_fp = compute_fingerprints(shuffled_attn, prefix_len)  # [H, D]

    # 4. Recover permutation
    recovered_pi = recover_permutation(orig_fp, shuf_fp)
    if verbose:
        print(f"Recovered pi:\n  {recovered_pi.tolist()}")

    # 5. Evaluate
    correct = (recovered_pi == pi).sum().item()
    if verbose:
        print(f"\nCorrect: {correct}/{H}")

    # 6. Cost matrix analysis
    cost = torch.cdist(shuf_fp, orig_fp)  # [H, H]
    true_costs = cost[torch.arange(H), pi]  # [H]
    min_costs = cost.min(dim=1).values  # [H]
    is_min = (true_costs <= min_costs + 1e-6)
    n_min = is_min.sum().item()
    if verbose:
        print(f"True match is nearest neighbor: {n_min}/{H}")

    # 7. Fingerprint distinctiveness
    fp_self_dist = torch.cdist(orig_fp, orig_fp)  # [H, H]
    fp_self_dist_no_diag = fp_self_dist + torch.eye(H) * fp_self_dist.max() * 2
    nearest_dists = fp_self_dist_no_diag.min(dim=1).values
    avg_attn_scale = orig_fp.norm(dim=1).mean().item()
    if verbose:
        print(f"Avg fingerprint norm: {avg_attn_scale:.4f}")
        print(f"Avg nearest-neighbor distance (different heads): {nearest_dists.mean().item():.6f}")
        ratio_str = f"{nearest_dists.mean().item() / avg_attn_scale:.4f}"
        print(f"Ratio (avg_nn_dist / avg_norm): {ratio_str}")

    return correct, H


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()

    # Apply chat template to each prompt
    messages_batch = [[{"role": "user", "content": p}] for p in prompts]
    texts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_batch
    ]

    # Tokenize with padding so all sequences share the same length L
    encodings = tokenizer(texts, add_special_tokens=False, padding=True, truncation=True, return_tensors="pt")

    input_ids = encodings["input_ids"]
    texts_str = '\n\n'.join(texts)
    print(f"prompts with chat template:\n{texts_str}")
    print(f"\ninput_ids:\n{input_ids}")
    print(f"input_ids shape: {input_ids.shape}")
    print(f"num layers: {model.config.num_hidden_layers}")
    print(f"num attention heads: {model.config.num_attention_heads}")

    # Find shared prefix length
    prefix_len = find_shared_prefix_len(input_ids)
    print(f"\nShared prefix length: {prefix_len}")
    print(f"Shared prefix tokens: {input_ids[0, :prefix_len].tolist()}")
    print(f"Shared prefix decoded: '{tokenizer.decode(input_ids[0, :prefix_len])}'")

    # Forward pass with output_attentions=True
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids.to(model.device),
            attention_mask=encodings["attention_mask"].to(model.device),
            output_attentions=True,
        )

    attentions = outputs.attentions  # tuple of (num_layers) [B, H, L, L]

    # --- Quick check: show layer 3 attention[:, :, 0, 0] ---
    layer3 = attentions[3].float().cpu()
    slice_00 = layer3[:, :, 0, 0]  # [5, 32]
    print(f"\nLayer 3 attention[:, :, 0, 0] (shape {slice_00.shape}):")
    print(slice_00)

    # --- Show consistency across samples at shared prefix ---
    print(f"\n--- Cross-sample consistency at shared prefix (layer 3) ---")
    for h in range(min(5, model.config.num_attention_heads)):
        vals = layer3[:, h, 0, 0]  # [5]
        print(f"  Head {h}: values={vals.tolist()},  std={vals.std().item():.6f}")

    # --- Run experiment on multiple layers ---
    print(f"\n{'#'*60}")
    print(f"# Permutation Recovery Experiment (no noise)")
    print(f"{'#'*60}")

    test_layers = [0, 3, 7, 15, 31]
    results = []
    for layer_id in test_layers:
        if layer_id >= len(attentions):
            continue
        attn_layer = attentions[layer_id].float().cpu()
        correct, total = run_experiment_for_layer(attn_layer, prefix_len, layer_id)
        results.append((layer_id, correct, total))

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary (seed=42, prefix_len={prefix_len}, no noise)")
    print(f"{'='*60}")
    print(f"{'Layer':>6}  {'Correct':>8}  {'Total':>6}  {'Accuracy':>8}")
    for layer_id, correct, total in results:
        print(f"{layer_id:>6}  {correct:>8}  {total:>6}  {correct/total:>8.1%}")

    # --- Noise sweep on layer 3 ---
    print(f"\n{'#'*60}")
    print(f"# Permutation Recovery under Noise (layer 3)")
    print(f"{'#'*60}")

    noise_levels = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    attn_layer3 = attentions[3].float().cpu()
    attn_std = attn_layer3.std().item()
    print(f"Layer 3 attn std: {attn_std:.6f}")
    print(f"Absolute noise std = noise_level x {attn_std:.6f}")

    noise_results = []
    for nl in noise_levels:
        correct, total = run_experiment_for_layer(
            attn_layer3, prefix_len, layer_id=3, seed=42,
            noise_level=nl, verbose=False,
        )
        abs_std = nl * attn_std
        noise_results.append((nl, abs_std, correct, total))
        print(f"  noise_level={nl:<7.4f}  (abs_std={abs_std:<10.6f})  "
              f"correct={correct}/{total}  acc={correct/total:.1%}")

    # --- Cross-layer sweep at fixed noise ---
    fixed_noise = 0.01
    print(f"\n{'#'*60}")
    print(f"# Cross-layer Recovery at noise_level={fixed_noise}")
    print(f"{'#'*60}")

    xlayer_results = []
    for layer_id in test_layers:
        if layer_id >= len(attentions):
            continue
        attn_layer = attentions[layer_id].float().cpu()
        correct, total = run_experiment_for_layer(
            attn_layer, prefix_len, layer_id, seed=42,
            noise_level=fixed_noise, verbose=False,
        )
        xlayer_results.append((layer_id, correct, total))
        print(f"  Layer {layer_id:<3}  correct={correct}/{total}  acc={correct/total:.1%}")


if __name__ == "__main__":
    main()
