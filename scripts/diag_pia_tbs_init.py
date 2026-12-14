#!/usr/bin/env python
"""Does PIA-TBS's own forward reproduce its attack target? (perfect-init test)

A zero top1 has two very different causes:

  * the optimisation never converges (lr / init scale), or
  * the attack forwards a *different* path than the one that produced the target
    hidden states -- then no amount of optimisation can ever match, and the loop
    just drifts.

This script separates them. It feeds the model the *true* embedding of the
evaluation batch and checks that the resulting hidden state equals the target
that `Defense.defend()` produced:

    cos(forward(embed(input_ids))[target_layer], defend(batch))  ->  must be 1.0

It also prints the true embedding scale next to the TBS initialisation scale, so
"the init is 1000x too small" (which makes the first steps diverge) becomes
visible.

    python scripts/diag_pia_tbs_init.py --defense plain --model qwen3.5-27b \
        --task medalpaca --target_layer 63 --gpus 0,1,2,3
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eia.common_run import common_parser, setup_gpus       # noqa: E402
from eia.data.glue import load_unified_dataset             # noqa: E402
from eia.defenses.auto_defense import AutoDefense           # noqa: E402
from eia.utils.manager import get_manager                   # noqa: E402


def parse_args():
    p = common_parser("Check PIA-TBS forward vs target (perfect init)")
    p.add_argument("--defense", type=str, required=True)
    p.add_argument("--target_layer", type=int, required=True)
    return p.parse_args()


def resolve_base_model(model):
    """Same resolution the attack uses (see PiaAttack._inversion_optimize)."""
    if hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
        return model.model
    if hasattr(model, 'base_model'):
        return model.base_model
    return model


def cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def main():
    args = parse_args()
    setup_gpus(args)
    manager = get_manager({
        "app_name": args.defense, "model_name": args.model, "task": args.task,
        "output_base_dir": args.output_dir, "saved_epochs": args.saved_epochs,
        "gradient_acc": args.gradient_acc, "seed": args.seed,
    })

    defense = (AutoDefense.from_name(args.defense).load().hook_model().set_mode("eval"))
    k = args.target_layer
    defense.set_defend_layer(k, keep_n_layers=k)     # same as the attack

    ds = load_unified_dataset(args.eval_task or args.task)
    dl = manager.prepare(defense.convert_dataset_to_dataloader(
        ds["validation"], 2, defense.task_info["type"], True,
        max_length=args.max_seq_length, shuffle=False))
    batch = next(iter(dl))

    # 1) the target the attack optimises against
    target = defense.defend(batch)[0]
    print(f"\n  target hidden states      : {tuple(target.shape)}  "
          f"rms={target.float().pow(2).mean().sqrt().item():.4f}")

    # 2) forward the same batch from the TRUE embedding, exactly like the
    #    attack does (`inputs_embeds`, truncated model, hidden_states[k]).
    emb_mod = defense.model.get_input_embeddings()
    E_true = emb_mod(batch["input_ids"].to(emb_mod.weight.device))
    base_model = resolve_base_model(defense.model)
    print(f"  resolved base_model       : {type(base_model).__name__}")
    with torch.no_grad():
        out = base_model(inputs_embeds=E_true.to(base_model.dtype),
                         attention_mask=batch["attention_mask"].to(base_model.device),
                         output_hidden_states=True)
    hs = out.hidden_states
    print(f"  len(hidden_states)        : {len(hs)}  (target_layer={k})")
    rec = hs[k]

    print(f"\n  cos(forward(E_true)[{k}], target) = {cos(rec, target):.6f}")
    print("    -> 1.0 means the attack's forward path matches the target;")
    print("       clearly < 1 means the two forward paths differ and the attack")
    print("       can never converge.")

    # 3) scale comparison: true embedding vs the TBS initialisation
    with torch.no_grad():
        true_norm = E_true.float().norm(dim=-1).mean().item()
        table_norm = emb_mod.weight.detach().float().norm(dim=-1).mean().item()
    N = emb_mod.weight.shape[1]              # TBS basis dim = H
    init_coef = 1.0 / N                      # rweight starts at 1/N, atan:5
    init_emb_norm = (torch.atan(torch.tensor(init_coef)) / torch.pi * 5.0).item() * N ** 0.5
    print(f"\n  |E_true| per position     : {true_norm:.4f}")
    print(f"  |embedding table| row mean: {table_norm:.4f}")
    print(f"  |TBS init vector| (est.)  : {init_emb_norm:.4f}")
    print(f"  ratio init/true           : {init_emb_norm / max(true_norm, 1e-9):.4f}")
    print("    a ratio far from 1 means the first steps have to move the vector")
    print("    by orders of magnitude, which diverges at a llama-tuned lr.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())