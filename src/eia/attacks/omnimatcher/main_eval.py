from accelerate.logging import get_logger

from eia.data.glue import load_unified_dataset
from eia.attacks.omnimatcher.attack import OmniMatcher
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_basic_log, setup_gpus


logger = get_logger(__name__)

def parse_args():
    parser = common_parser("OmniMatcher")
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
    return args

if __name__ == "__main__":

    args = parse_args()
    setup_gpus(args)

    branch = 'omnimatcher'
    manager = get_manager({'app_name': args.defense,
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed})
    raw_datasets = load_unified_dataset(args.eval_task or args.task)

    common_basic_log()
    
    omni = OmniMatcher().load(branch=branch).configure(raw_datasets, train=False)
    omni.set_max_candidates(10)
    omni.add_topk_metric(10)
    eval_metric = omni.eval(log=False)
    logger.info(f"{eval_metric}")