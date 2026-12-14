"""
main.py — Knn attack entry point.

Usage::

    python -m eia.attacks.knn.main --defense obfuslm-e0.1
"""

from accelerate.logging import get_logger
from datasets import concatenate_datasets
from transformers import AutoModel

from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, common_basic_log
from eia.attacks.knn.attack import KnnAttack, KnnConfig


logger = get_logger(__name__)

def parse_args():
    parser = common_parser("KNN")
    parser.add_argument(
        "--defense",
        type=str,
        help="The defense to attack.",
    )
    parser.add_argument(
        "--target_layer",
        type=int,
        default=3,
        help="-1 for word embedding, or an integer >= 0 for a hidden state layer"
    )

    args = parser.parse_args()
    if args.eval_task is None:
        args.eval_task = args.task
    return args

if __name__ == "__main__":

    args = parse_args()

    branch = 'knn'
    manager = get_manager({'app_name': args.defense,
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers(branch=branch)
    raw_datasets = load_unified_dataset(args.eval_task or args.task)

    common_basic_log()

    knn_config = KnnConfig(
        base_model_name=args.model,
        defense=args.defense,
        target_layer=args.target_layer,
        max_length=args.max_seq_length,
        batch_size=args.batch,
    )
    knn = KnnAttack(knn_config).configure(raw_datasets)
    eval_metric = knn.eval()
    logger.info(f"{eval_metric}")

    manager.save_json(eval_metric, 'eval-results.json', branch=branch)
    manager.save_json(vars(args), 'run.json', branch=branch)
    knn.save(branch=branch)
