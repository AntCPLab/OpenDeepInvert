"""
Main entry point for PIA white-box inversion attacks.

Usage examples:
    # ER attack on layer 3
    python -m eia.attacks.pia.main --defense plain --model roberta --task sst2 --target_layer 3 --attack_type er

    # TS attack on layer 5
    python -m eia.attacks.pia.main --defense plain --model roberta --task sst2 --target_layer 5 --attack_type ts

    # TBS attack on layer 3 with atan:5 change-of-variable
    python -m eia.attacks.pia.main --defense plain --model roberta --task sst2 --target_layer 3 --attack_type tbs --tbs_changevar atan:5

    # DEML attack on layer 3 with refinement
    python -m eia.attacks.pia.main --defense plain --model roberta --task sst2 --target_layer 3 --attack_type deml --num_steps 2000
"""

from accelerate.logging import get_logger

from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_basic_log, setup_gpus
from eia.attacks.pia.attack import PiaAttack, PiaConfig


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("PIA White-box Inversion Attack")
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
        help="The layer index from which the adversary has access to hidden states. "
             "-1 for word embedding, >= 0 for a hidden state layer.",
    )
    parser.add_argument(
        "--attack_type",
        type=str,
        default='er',
        choices=['er', 'ts', 'tbs', 'deml'],
        help="Attack variant: 'er' (Embedding Recovery), 'ts' (Token Selection), "
             "'tbs' (Token Basis Selection), 'deml' (DEML cosine+refinement).",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=2000,
        help="Number of optimization steps.",
    )
    parser.add_argument(
        "--attack_lr",
        type=float,
        default=1e-3,
        help="Learning rate for the inversion optimization. Adam moves each "
             "coordinate by ~lr per step; for TBS the coefficients are ~|emb|/"
             "sqrt(H) (~0.012 at H=5120), so 0.01 diverges and 1e-3 converges.",
    )
    parser.add_argument(
        "--optim_name",
        type=str,
        default='AdamW',
        help="Optimizer name (e.g., 'AdamW', 'SGD', 'Adam').",
    )
    parser.add_argument(
        "--wd_l1",
        type=float,
        default=0.0,
        help="L1 regularization weight.",
    )
    parser.add_argument(
        "--wd_l2",
        type=float,
        default=0.0,
        help="L2 regularization weight (weight decay).",
    )
    parser.add_argument(
        "--in_state_loss",
        type=str,
        default='mse',
        choices=['mse', 'cos'],
        help="Loss function for matching hidden states.",
    )
    parser.add_argument(
        "--tbs_changevar",
        type=str,
        default='atan:5',
        help="Change-of-variable method for TBS (e.g., 'atan:5', 'tanh:5', 'direct:1').",
    )
    parser.add_argument(
        "--singular",
        action='store_true',
        help="Whether to use the original singular basis (default: use transposed/unbiased basis).",
    )
    parser.add_argument(
        "--init",
        type=str,
        default=None,
        help="Initialization function for the optimized variable (e.g., 'ones', 'zeros', 'rand'). "
             "Default: 'ones' for ts/tbs, 'zeros' for er.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default='float32',
        choices=['float16', 'float32', 'bfloat16'],
        help="PyTorch dtype for model.",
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
        action='store_true',
        default=True,
        help="DEML: enable post-optimization refinement.",
    )
    parser.add_argument(
        "--deml_no_refine",
        action='store_true',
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
        action='store_true',
        help="DEML refinement: disable perplexity-based candidates.",
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":

    args = parse_args()
    setup_gpus(args)

    branch = f'pia-{args.attack_type}'
    manager = get_manager({
        'app_name': args.defense,
        'model_name': args.model,
        'task': args.task,
        'output_base_dir': args.output_dir,
        'saved_epochs': 3,
        'gradient_acc': args.gradient_acc,
        'seed': args.seed,
    }).init_trackers(branch=branch)

    raw_datasets = load_unified_dataset(args.eval_task or args.task)

    common_basic_log()

    pia_config = PiaConfig(
        base_model_name=args.model,
        defense=args.defense,
        target_layer=args.target_layer,
        attack_type=args.attack_type,
        num_steps=args.num_steps,
        lr=args.attack_lr,
        optim_name=args.optim_name,
        wd_l1=args.wd_l1,
        wd_l2=args.wd_l2,
        in_state_loss=args.in_state_loss,
        tbs_changevar=args.tbs_changevar,
        singular=args.singular,
        init=args.init,
        batch_size=args.batch,
        max_length=args.max_seq_length,
        dtype=args.dtype,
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
    eval_metric = pia.eval()
    logger.info(f"{eval_metric}")

    manager.save_json(eval_metric, 'eval-results.json', branch=branch)
    manager.save_json(vars(args), 'run.json', branch=branch)
    pia.save(branch=branch)
