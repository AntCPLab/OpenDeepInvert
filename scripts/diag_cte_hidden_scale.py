#!/usr/bin/env python
"""Diagnose the hidden-state scale that CteExtractor hands to the attack.

Background: PIA / InvBERT / KNN call

    .set_defend_layer(target_layer, keep_n_layers=target_layer)

`keep_n_layers` is not a memory optimisation — it is what makes
``outputs.hidden_states[target_layer]`` the model's **last** state, which is the
one the final RMSNorm has been applied to. Without the truncation the target
layer is an intermediate, *pre-norm* state whose magnitude is ~30x smaller, and
PIA's optimisation collapses (top1 = 0).

That trick silently depends on three things about the architecture:

  1. the list mutated by ``set_hidden_layers`` is the one ``forward`` iterates;
  2. the model applies its final norm *after* the layer stack and appends that
     post-norm state as the **last** entry of ``hidden_states``;
  3. ``len(hidden_states) == keep_n_layers + 1``, so the last entry really is
     ``hidden_states[target_layer]``.

Llama satisfies all three (verified: rms 0.999 post-norm vs 0.025 pre-norm).
Hybrid models (Qwen3.5: GatedDeltaNet + full attention) may not, which is why
this script exists.

Run it with the same arguments as the failing attack run::

    python scripts/diag_cte_hidden_scale.py \
        --defense plain --model qwen3.5-27b --task medalpaca --target_layer 20 --gpus 0

Verdict line at the end tells you which case you are in.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eia.common_run import common_parser, setup_gpus          # noqa: E402
from eia.defenses.auto_defense import AutoDefense             # noqa: E402
from eia.utils.cte import get_hidden_layers                   # noqa: E402
from eia.utils.manager import get_manager                     # noqa: E402


def parse_args():
    p = common_parser("Diagnose CteExtractor hidden-state scale (keep_n_layers)")
    p.add_argument("--defense", type=str, required=True,
                   help="Same value as the attack's --defense (e.g. 'plain').")
    p.add_argument("--target_layer", type=int, default=3,
                   help="Same value as the attack's --target_layer.")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--text", type=str, default="Hello world, this is a diagnostic probe.",
                   help="Probe text; any in-vocabulary text works.")
    p.add_argument("--check_base_embedding", action="store_true",
                   help="Also load the base model's embedding table and reproduce "
                        "PIA's decode with it. Costs one extra copy of the model.")
    return p.parse_args()


def unwrap(model):
    """PeftModel -> LoraModel -> ForCausalLM -> Model."""
    inner, guard = model, 0
    while hasattr(inner, "base_model") and inner.base_model is not inner and guard < 8:
        inner, guard = inner.base_model, guard + 1
    return inner


def find_final_norm(model):
    """Locate the norm applied after the layer stack, for several nestings."""
    inner = unwrap(model)
    for path in ("norm", "model.norm", "language_model.norm",
                 "model.language_model.norm", "text_model.norm",
                 "model.text_model.norm", "transformer.norm"):
        obj, ok = inner, True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, torch.nn.Module):
            return path, obj
    return None, None


def rms(t):
    return t.float().pow(2).mean().sqrt().item()


def cfg_vocab(cfg):
    """``vocab_size`` sits on the top-level config or a nested text config.

    Hybrid / multimodal checkpoints (e.g. Qwen3.5) often leave the top-level
    ``vocab_size`` unset, so reading it directly yields None and any comparison
    against it is meaningless.
    """
    for path in ("vocab_size", "text_config.vocab_size",
                 "language_config.vocab_size", "llm_config.vocab_size"):
        obj, ok = cfg, True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, int):
            return obj
    return None


def apply_final_norm(hs, norm_mod):
    """Run the real norm module, just moving the input to its device.

    Re-implementing RMSNorm by hand is not safe: some architectures compute
    ``x * weight`` and others ``x * (1 + weight)`` (Gemma-style), so a hand
    rolled replay can be off by a large factor and produce a false "BROKEN".
    ``device_map='auto'`` puts the norm on a different shard than ``hs``, which
    is why the input has to be moved first.
    """
    try:
        dev = next(norm_mod.parameters()).device
    except (StopIteration, AttributeError):
        dev = hs.device
    return norm_mod(hs.detach().to(dev)).detach().float().cpu()


def probe(model, ids, mask, tag):
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask,
                    output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    print(f"  [{tag}] len(hidden_states) = {len(hs)}")
    print(f"  [{tag}] rms(hs[{len(hs) - 2}]) = {rms(hs[-2]):.4f}   (second to last)")
    print(f"  [{tag}] rms(hs[-1])      = {rms(hs[-1]):.4f}   (last)")
    return hs


def main():
    args = parse_args()
    setup_gpus(args)

    manager = get_manager({
        "app_name": args.defense,
        "model_name": args.model,
        "task": args.task,
        "output_base_dir": args.output_dir,
        "saved_epochs": args.saved_epochs,
        "gradient_acc": args.gradient_acc,
        "seed": args.seed,
    })

    # Exactly the chain the attacks use, minus the truncation (applied below).
    defense = (
        AutoDefense.from_name(args.defense)
        .load()
        .hook_model()
        .set_mode("eval")
    )
    model = defense.model
    k = args.target_layer
    is_peft = type(model).__name__.startswith("Peft")

    print("\n================ setup ================")
    print(f"  defense            : {args.defense}")
    print(f"  model wrapper      : {type(model).__name__} (peft={is_peft})")
    print(f"  model_type         : {model.config.model_type}")
    print(f"  dtype              : {next(model.parameters()).dtype}")
    print(f"  config.num_hidden_layers = {model.config.num_hidden_layers}")
    print(f"  layer_types        : {getattr(model.config, 'layer_types', None)}")
    try:
        print(f"  get_hidden_layers() len = {len(get_hidden_layers(model))}")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  get_hidden_layers() FAILED: {exc!r}")
        print("  -> hidden_layers_map is wrong for this architecture; truncation cannot work.")
        return 1
    norm_path, norm_mod = find_final_norm(model)
    print(f"  final norm module  : {norm_path} ({type(norm_mod).__name__ if norm_mod else 'NOT FOUND'})")

    # ---- probe text -------------------------------------------------------
    tok = getattr(defense, "shuffled_tokenizer", None) or defense.native_tokenizer
    device = model.device
    enc = tok(args.text, return_tensors="pt", truncation=True, max_length=32)
    ids = enc["input_ids"].to(device)
    mask = torch.ones_like(ids)
    batch = {"input_ids": ids, "attention_mask": mask}

    print("\n========= 1) BEFORE truncation (what the old code did) =========")
    hs_full = probe(model, ids, mask, "full")
    post_norm_rms = rms(hs_full[-1])
    if 0 <= k < len(hs_full):
        print(f"  rms(hs[{k}]) = {rms(hs_full[k]):.4f}   "
              f"<- the state PIA sees with keep_n_layers=-1")
    print(f"  post-norm reference rms = {post_norm_rms:.4f}")

    if k < 1:
        print("\n  target_layer < 1 (embedding / first layer): truncation is a no-op, "
              "nothing more to check.")
        return 0

    # ---- truncate the same way PIA does ----------------------------------
    prev = model.config.num_hidden_layers
    defense.set_defend_layer(k, keep_n_layers=k)
    print("\n========= 2) AFTER set_defend_layer(k, keep_n_layers=k) =========")
    print(f"  layers now            : {len(get_hidden_layers(model))} (expected {k})")
    print(f"  config.num_hidden_layers {prev} -> {model.config.num_hidden_layers} "
          f"(NOT updated by set_hidden_layers)")
    gc.collect()
    torch.cuda.empty_cache()

    hs_tr = probe(model, ids, mask, "trunc")

    # ---- what the attack actually receives -------------------------------
    print("\n========= 3) what the attack receives (defense.defend) =========")
    pia_hidden = defense.defend(batch)[0]
    pia_rms = rms(pia_hidden)
    print(f"  rms(defend(...)[0]) = {pia_rms:.4f}")
    print(f"  shape               = {tuple(pia_hidden.shape)}")

    # ---- 4) decode plumbing (cheap, no optimisation) ---------------------
    # Independent of the extractor: PIA decodes with check_results_topk against
    # `self.embedding_weight`, which comes from the *base* model, while the
    # references are `batch['original_input_ids']`. A vocabulary/id-space
    # mismatch here gives top1 = 0 no matter how good the optimisation is.
    print("\n========= 4) decode plumbing =========")
    try:
        from eia.attacks.pia.utils import check_results_topk
        from eia.data.glue import load_unified_dataset
        from eia.model_mapping import model_lookup
        from transformers import AutoConfig

        ds = load_unified_dataset(args.eval_task or args.task)
        dl = defense.convert_dataset_to_dataloader(
            ds["validation"], 2, defense.task_info["type"], True,
            max_length=args.max_seq_length, shuffle=False,
        )
        batch = next(iter(manager.prepare(dl)))
        ids_eval = batch["input_ids"]
        orig_eval = batch.get("original_input_ids")
        same = (bool(torch.equal(ids_eval.cpu(), orig_eval.cpu()))
                if orig_eval is not None else None)
        print(f"  original_input_ids present={orig_eval is not None}, "
              f"identical to input_ids={same}  (plain defense must be True)")

        emb = defense.model.get_input_embeddings()
        W = emb.weight.detach()
        E = emb(ids_eval.to(W.device)).detach()
        k1 = check_results_topk(E, W, k=1)[:, :, 0]
        round_trip = (k1 == ids_eval.to(k1.device)).float().mean().item()
        print(f"  defense embedding {tuple(W.shape)}")
        print(f"  nearest-neighbour round trip on the defense's own table: "
              f"top1 = {round_trip:.4f}  (must be 1.0)")

        base_cfg = AutoConfig.from_pretrained(model_lookup.get(args.model, args.model))
        base_vocab = cfg_vocab(base_cfg)
        rel = ("MATCH" if base_vocab == W.shape[0]
               else f"DIFFERENT (base {base_vocab} vs defense {W.shape[0]})")
        print(f"  base model vocab_size = {base_vocab}: {rel}")
        if base_vocab is not None and base_vocab < W.shape[0]:
            n_oob = int((ids_eval >= base_vocab).sum())
            print(f"  positions whose id >= base vocab: {n_oob} "
                  f"(these can never be decoded correctly)")

        # Reproduce exactly what PIA does: it decodes with the *base* model's
        # embedding table, not the defense model's. If that table is not the
        # same set of rows, top1 is 0 no matter how good the optimisation is.
        if args.check_base_embedding:
            from eia.defenses.basic_defense import auto_model_class
            print("  loading the base model's embedding (this is what PIA decodes with) ...")
            # Same Auto* class the defense was loaded with; `AutoModel` resolves
            # some configs (Qwen3.5) to a wrapper whose parameter names do not
            # match the checkpoint, leaving every tensor at random init.
            base = auto_model_class(defense.task_info['type']).from_pretrained(
                model_lookup.get(args.model, args.model),
                dtype=torch.bfloat16, device_map="auto")
            Wb = base.get_input_embeddings().weight.detach()
            print(f"  base embedding {tuple(Wb.shape)}")
            n = min(Wb.shape[0], W.shape[0])
            sample = torch.randperm(n)[:1024]
            rows_same = torch.allclose(
                Wb[sample].float().cpu(),
                W[sample.to(W.device)].float().cpu(), atol=1e-3)
            print(f"  sampled {len(sample)} rows identical: {rows_same}")
            kb = check_results_topk(E.float(), Wb.float(), k=1)[:, :, 0]
            acc_b = (kb == ids_eval.to(kb.device)).float().mean().item()
            print(f"  PIA-style decode (base table) top1 = {acc_b:.4f}")
            print("    ~1.0 -> table is fine;  ~0 -> the attack's decode is broken")
            del base, Wb
            gc.collect()
            torch.cuda.empty_cache()
    except Exception as exc:                                   # noqa: BLE001
        print(f"  skipped: {exc!r}")

    # ---- verdict ---------------------------------------------------------
    # Exact criterion: hs_full[i] is the *output of layer i-1* (hs_full[0] is
    # the embedding), so the output of layer k-1 is hs_full[k]. If truncation
    # really makes the target state the model's final one, then
    #     hs_trunc[-1]  ==  final_norm(hs_full[k])
    # Comparing rms against the full model's last state is NOT valid: both are
    # the same norm applied to different inputs, and its gain
    # (rms(gamma * x_hat) / rms(x)) varies a lot between layers.
    print("\n=================== verdict ===================")
    if len(hs_tr) != k + 1:
        print(f"  BROKEN (convention): len(hidden_states) = {len(hs_tr)}, expected {k + 1}.")
        print("  The appended states do not follow 'one per layer + final', so")
        print("  hidden_states[target_layer] is not the final post-norm state.")
        print("  Fix: normalise explicitly in CteExtractor.forward instead of relying")
        print("  on truncation.")
        return 2

    if norm_mod is None:
        print("  Cannot decide: no final norm module found for this architecture.")
        return 2

    got = hs_tr[-1].detach().float().cpu()
    print(f"  hs_trunc[-1] rms = {rms(got):.4f}")
    print(f"  final norm module: {norm_path} ({type(norm_mod).__name__})")

    kept_ok = all(
        torch.allclose(hs_tr[i].float().cpu(), hs_full[i].float().cpu(), atol=1e-4)
        for i in range(min(k, len(hs_tr) - 1))
    )
    print(f"  kept layers unchanged by truncation: {kept_ok}")

    # Under the usual convention hs_full[i] is the *output of layer i-1*, so the
    # target layer's output is hs_full[k]. Do not assume it: probe a few indices
    # for both "raw" and "normed" and report which one hs_trunc[-1] actually
    # matches (cosine + residual after removing the best scalar scale). This
    # distinguishes "wrong index" from "norm never applied" from "something else
    # happens after the norm", instead of guessing.
    print("\n  candidate mapping of hs_trunc[-1]:")
    print(f"    {'idx':>4}{'source':>7}{'rms':>9}{'cos':>9}{'scale':>9}{'resid':>9}")
    target = got.flatten()
    best = (float("inf"), None)
    for i in range(max(0, k - 2), min(len(hs_full), k + 3)):
        for tag, cand in (("raw", hs_full[i].detach().float().cpu()),
                          ("norm", apply_final_norm(hs_full[i], norm_mod))):
            a = cand.flatten()
            cos = torch.nn.functional.cosine_similarity(a, target, dim=0).item()
            scale = (a @ target) / (a @ a).clamp_min(1e-12)
            resid = ((target - scale * a).norm() / target.norm()).item()
            mark = ""
            if resid < best[0]:
                best = (resid, (i, tag))
                mark = "  <-- best"
            print(f"    {i:>4}{tag:>7}{rms(cand):>9.4f}{cos:>9.4f}"
                  f"{scale:>9.4f}{resid:>9.4f}{mark}")

    resid, (i_best, tag_best) = best
    print(f"\n  best match: {tag_best}(hs_full[{i_best}])  resid = {resid:.4f}")

    if resid >= 0.05:
        print("  NO MATCH: hs_trunc[-1] is neither the raw nor the normed state of any")
        print("  nearby index. The truncated forward does something else (an extra op")
        print("  after the norm, or it appends a different tensor). Compare the two")
        print("  tensors directly to see what changed.")
        return 4
    if (i_best, tag_best) == (k, "norm"):
        print("  OK: the target state IS the final-normed output of the target layer;")
        print("  keep_n_layers works on this architecture. If top1 is still 0, the")
        print("  problem is elsewhere (look at the other model / the decode step).")
        return 0
    if tag_best == "raw":
        print("  BROKEN (pre-norm): the target state is the un-normalised output of")
        print(f"  layer {i_best - 1}. This is the top1=0 bug. Fix: apply the final norm")
        print("  explicitly in CteExtractor.forward, e.g.")
        print("      hs = outputs.hidden_states[self.target_layer]")
        print("      if self.target_layer < len(outputs.hidden_states) - 1:")
        print("          hs = final_norm(hs)")
        print(f"  (final norm module here: {norm_path})")
        return 3
    print(f"  BROKEN (index): hs_trunc[-1] matches norm(hs_full[{i_best}]), not")
    print(f"  norm(hs_full[{k}]) -- the hidden_states indexing of this architecture is")
    print("  offset. Map the layer index explicitly instead of using target_layer.")
    return 5


if __name__ == "__main__":
    raise SystemExit(main())