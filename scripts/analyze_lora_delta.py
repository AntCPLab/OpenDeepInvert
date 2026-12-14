"""
Analyze per-layer weight changes after LoRA fine-tuning.

Loads a base model + a saved LoRA adapter, computes the effective weight
update ΔW = scale * B @ A for each adapted module, and reports
relative change ||ΔW||_F / ||W||_F and cosine similarity cos(W, W+ΔW) per layer.

Usage:
  python scripts/analyze_lora_delta.py \
      --model llama3.2-3b \
      --adapter_path save/models/<project>-<model>-<task>/<branch>
"""

import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from peft import PeftModel, PeftConfig


def get_hidden_layers(model):
    """Get the list of transformer layers from a HuggingFace model."""
    model_type = model.config.model_type
    attr_map = {
        'llama': 'model.layers',
        'mistral': 'model.layers',
        'qwen2': 'model.layers',
    }
    obj = model
    for attr in attr_map.get(model_type, 'model.layers').split('.'):
        obj = getattr(obj, attr)
    return obj


def analyze_lora_module(base_layer, lora_A_weight, lora_B_weight, scaling, device='cpu'):
    """
    Compute change metrics for a single LoRA-adapted module.

    ΔW = scaling * B @ A
    W  = base_layer.weight

    Returns: (delta_norm, base_norm, rel_change, cos_sim)
    """
    A = lora_A_weight.to(device, dtype=torch.float32)  # [r, in]
    B = lora_B_weight.to(device, dtype=torch.float32)  # [out, r]
    W = base_layer.weight.data.to(device, dtype=torch.float32)  # [out, in]

    delta = scaling * (B @ A)  # [out, in]

    delta_norm = delta.norm().item()
    base_norm = W.norm().item()
    rel_change = delta_norm / (base_norm + 1e-12)
    cos_sim = torch.nn.functional.cosine_similarity(
        W.flatten().unsqueeze(0), (W + delta).flatten().unsqueeze(0)
    ).item()

    return delta_norm, base_norm, rel_change, cos_sim


def main():
    parser = argparse.ArgumentParser(description="Analyze LoRA per-layer weight changes")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name in model_mapping (e.g. llama3.2-3b)")
    parser.add_argument("--adapter_path", type=str, required=True,
                        help="Path to saved LoRA adapter directory")
    args = parser.parse_args()

    from eia.model_mapping import model_lookup

    print(f"Loading base model: {model_lookup[args.model]}")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_lookup[args.model],
        dtype=torch.bfloat16,
        device_map='cpu',
    )

    print(f"Loading LoRA adapter: {args.adapter_path}")
    peft_cfg = PeftConfig.from_pretrained(args.adapter_path)

    # The saved adapter may have a resized embedding (extra special tokens added
    # during training). Resize the base model to match before loading the adapter.
    from transformers import AutoTokenizer
    saved_tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)
    saved_vocab_size = len(saved_tokenizer)
    base_vocab_size = base_model.get_input_embeddings().weight.shape[0]
    if saved_vocab_size != base_vocab_size:
        print(f"Resizing embedding: {base_vocab_size} → {saved_vocab_size}")
        base_model.resize_token_embeddings(saved_vocab_size)

    scaling = peft_cfg.lora_alpha / peft_cfg.r
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_path)
    lora_r = peft_cfg.r
    lora_alpha = peft_cfg.lora_alpha
    target_modules = list(peft_cfg.target_modules)
    print(f"LoRA config: r={lora_r}, alpha={lora_alpha}, scale={scaling:.4f}, "
          f"target_modules={target_modules}")

    # Unwrap the PEFT model to access base + lora layers
    base = peft_model.base_model.model  # the underlying HF model

    n_layers = len(get_hidden_layers(base))
    print(f"\n{'='*90}")
    print(f"{'Layer':>6} | {'Module':>10} | {'||ΔW||_F':>12} | {'||W||_F':>12} | "
          f"{'||ΔW||/||W||':>14} | {'cos(W, W+ΔW)':>14}")
    print(f"{'='*90}")

    # Per-module aggregation
    module_stats = {}  # module_name -> list of (rel_change, cos_sim) per layer
    layer_aggs = []    # list of (layer_idx, avg_rel_change, avg_cos_sim)

    for layer_idx in tqdm(range(n_layers), desc="Analyzing layers"):
        layer = get_hidden_layers(base)[layer_idx]

        # Find all LoRA-adapted sub-modules within this layer
        lora_modules_found = []

        def find_lora_in(module, prefix=''):
            for name, child in module.named_children():
                full_name = f"{prefix}.{name}" if prefix else name
                if hasattr(child, 'lora_A') and hasattr(child, 'lora_B'):
                    lora_modules_found.append((full_name, child))
                else:
                    find_lora_in(child, full_name)

        find_lora_in(layer)

        layer_rel_changes = []
        layer_cos_sims = []

        for module_name, lora_module in sorted(lora_modules_found):
            base_layer = lora_module.base_layer  # original nn.Linear
            lora_A_weight = lora_module.lora_A['default'].weight  # [r, in_dim]
            lora_B_weight = lora_module.lora_B['default'].weight  # [out_dim, r]

            delta_norm, base_norm, rel_change, cos_sim = analyze_lora_module(
                base_layer, lora_A_weight, lora_B_weight, scaling, device='cpu'
            )

            print(f"{layer_idx:>6} | {module_name:>10} | {delta_norm:>12.6f} | "
                  f"{base_norm:>12.4f} | {rel_change:>14.8f} | {cos_sim:>14.10f}")

            short_name = module_name.split('.')[-1]  # e.g. 'q_proj'
            if short_name not in module_stats:
                module_stats[short_name] = []
            module_stats[short_name].append((rel_change, cos_sim))

            layer_rel_changes.append(rel_change)
            layer_cos_sims.append(cos_sim)

        if layer_rel_changes:
            avg_rel = np.mean(layer_rel_changes)
            avg_cos = np.mean(layer_cos_sims)
            layer_aggs.append((layer_idx, avg_rel, avg_cos))

    # Summary by module type
    print(f"\n{'='*70}")
    print("Summary by module type (averaged across all layers):")
    print(f"{'='*70}")
    print(f"{'Module':>10} | {'Avg ||ΔW||/||W||':>18} | {'Avg cos(W, W+ΔW)':>18} | {'Min cos':>10} | {'Max cos':>10}")
    print(f"{'-'*70}")
    for module_name in sorted(module_stats.keys()):
        stats = module_stats[module_name]
        rel_changes = [s[0] for s in stats]
        cos_sims = [s[1] for s in stats]
        print(f"{module_name:>10} | {np.mean(rel_changes):>18.8f} | "
              f"{np.mean(cos_sims):>18.10f} | {np.min(cos_sims):>10.10f} | {np.max(cos_sims):>10.10f}")

    # Summary by layer
    print(f"\n{'='*60}")
    print("Summary by layer (averaged across all modules):")
    print(f"{'='*60}")
    print(f"{'Layer':>6} | {'Avg ||ΔW||/||W||':>18} | {'Avg cos':>14}")
    print(f"{'-'*60}")
    for layer_idx, avg_rel, avg_cos in layer_aggs:
        print(f"{layer_idx:>6} | {avg_rel:>18.8f} | {avg_cos:>14.10f}")

    # Overall
    all_rel = [s[0] for stats in module_stats.values() for s in stats]
    all_cos = [s[1] for stats in module_stats.values() for s in stats]
    print(f"\n{'='*60}")
    print(f"Overall: avg ||ΔW||/||W|| = {np.mean(all_rel):.8f}, "
          f"avg cos(W, W+ΔW) = {np.mean(all_cos):.10f}")
    print(f"         min cos = {np.min(all_cos):.10f}, max cos = {np.max(all_cos):.10f}")
    print(f"         cos < 0.99999 layers (heavily changed): {sum(1 for c in all_cos if c < 0.99999)}/{len(all_cos)}")


if __name__ == "__main__":
    main()
