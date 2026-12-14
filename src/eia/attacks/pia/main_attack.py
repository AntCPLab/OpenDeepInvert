"""
Demo script: run PIA white-box inversion on a single batch and print
original vs. recovered sentences side-by-side.

Usage example:
    python -m eia.attacks.pia.main_attack \
        --defense plain --model roberta --task sst2 \
        --target_layer 3 --attack_type er --num_steps 2000

    python -m eia.attacks.pia.main_attack \
        --defense plain --model roberta --task sst2 \
        --target_layer 3 --attack_type deml --num_steps 2000
"""

from accelerate.logging import get_logger

from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_basic_log
from eia.attacks.pia.attack import PiaAttack, PiaConfig


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("PIA White-box Inversion Attack (single-batch demo)")
    parser.add_argument(
        "--defense",
        type=str,
        required=True,
        help="The defense to attack (e.g., 'plain', 'obfuslm', etc.).",
    )
    parser.add_argument(
        "--target_layer",
        type=int,
        default=3,
        help="-1 for word embedding, or an integer >= 0 for a hidden state layer",
    )
    parser.add_argument(
        "--attack_type",
        type=str,
        default="er",
        choices=["er", "ts", "tbs", "deml"],
        help="Attack variant: 'er', 'ts', 'tbs', or 'deml'.",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=2000,
        help="Number of optimisation steps.",
    )
    parser.add_argument(
        "--attack_lr",
        type=float,
        default=1e-3,
        help="Learning rate for the inversion optimisation. Adam moves each "
             "coordinate by ~lr per step; for TBS the coefficients are ~|emb|/"
             "sqrt(H) (~0.012 at H=5120), so 0.01 diverges and 1e-3 converges.",
    )
    parser.add_argument(
        "--in_state_loss",
        type=str,
        default="mse",
        choices=["mse", "cos"],
        help="Loss function for matching hidden states.",
    )
    parser.add_argument(
        "--tbs_changevar",
        type=str,
        default="atan:5",
        help="Change-of-variable for TBS (e.g., 'atan:5').",
    )
    parser.add_argument(
        "--singular",
        action="store_true",
        help="Use original singular basis for TBS.",
    )
    # --- DEML-specific arguments ---
    parser.add_argument(
        "--deml_alpha",
        type=float,
        default=1e-3,
        help="DEML: weight for ReLU range constraint.",
    )
    parser.add_argument(
        "--deml_clip",
        type=float,
        default=0.0,
        help="DEML: clip range per step (0 = disabled).",
    )
    parser.add_argument(
        "--deml_init_std",
        type=float,
        default=0.1,
        help="DEML: std / range for uniform init.",
    )
    parser.add_argument(
        "--deml_refine",
        action="store_true",
        default=True,
        help="DEML: enable post-optimization refinement.",
    )
    parser.add_argument(
        "--deml_no_refine",
        action="store_true",
        help="DEML: disable post-optimization refinement.",
    )
    parser.add_argument(
        "--deml_top_k_cos",
        type=int,
        default=10,
        help="DEML refinement: number of cosine candidates.",
    )
    parser.add_argument(
        "--deml_top_k_ppl",
        type=int,
        default=10,
        help="DEML refinement: number of perplexity candidates.",
    )
    parser.add_argument(
        "--deml_no_perplexity",
        action="store_true",
        help="DEML refinement: disable perplexity-based candidates.",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=8,
        help="Number of sentences to display.",
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":

    args = parse_args()

    branch = f"pia-{args.attack_type}"
    manager = get_manager(
        {
            "app_name": args.defense,
            "model_name": args.model,
            "task": args.task,
            "output_base_dir": args.output_dir,
            "saved_epochs": 3,
            "gradient_acc": args.gradient_acc,
            "seed": args.seed,
        }
    )
    raw_datasets = load_unified_dataset(args.eval_task or args.task)

    common_basic_log()

    pia_config = PiaConfig(
        base_model_name=args.model,
        defense=args.defense,
        target_layer=args.target_layer,
        attack_type=args.attack_type,
        num_steps=args.num_steps,
        lr=args.attack_lr,
        in_state_loss=args.in_state_loss,
        tbs_changevar=args.tbs_changevar,
        singular=args.singular,
        batch_size=args.batch,
        max_length=args.max_seq_length,
        # DEML-specific
        deml_alpha=args.deml_alpha,
        deml_clip=args.deml_clip,
        deml_init_std=args.deml_init_std,
        deml_refine=(not args.deml_no_refine),
        deml_top_k_cos=args.deml_top_k_cos,
        deml_top_k_ppl=args.deml_top_k_ppl,
        deml_use_perplexity=(not args.deml_no_perplexity),
    )

    pia = PiaAttack(pia_config).configure(raw_datasets)

    # ---- grab one batch and run the attack ----
    n = args.n_samples
    batch = next(iter(pia.eval_dataloader))
    # Slice to n samples (keep every tensor key)
    batch = {k: v[:n] if hasattr(v, "__getitem__") else v for k, v in batch.items()}

    batch["hidden_states"], _ = pia.real_defense.defend(batch)[:2]
    batch["sanitized_input_ids"] = batch["input_ids"]
    batch["input_ids"] = batch["original_input_ids"]

    valid_ids = batch["attention_mask"] != 0

    res = pia.attack(batch["hidden_states"], batch["attention_mask"])

    recovered = res[:, :, 0]  # top-1 prediction  [B, L]
    recovered[valid_ids == 0] = pia.tokenizer.pad_token_id
    recovered_sents = [
        pia.tokenizer.decode(item, skip_special_tokens=True) for item in recovered
    ]
    original_sents = [
        pia.tokenizer.decode(item, skip_special_tokens=True)
        for item in batch["input_ids"]
    ]

    print(f"\n{'='*60}")
    print(f"PIA-{args.attack_type.upper()} | layer={args.target_layer} | "
          f"steps={args.num_steps} | loss={args.in_state_loss}")
    print(f"{'='*60}")
    for i in range(n):
        print(f"\n--- sample {i+1} ---")
        print("original :", original_sents[i])
        print("recovered:", recovered_sents[i])
    print(f"\n{'='*60}")
