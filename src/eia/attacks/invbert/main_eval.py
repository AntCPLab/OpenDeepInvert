from accelerate.logging import get_logger

from eia.data.glue import load_unified_dataset
from eia.attacks.invbert.attack import InvBert, InvBertConfig
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_basic_log, setup_gpus


logger = get_logger(__name__)

def parse_args():
    parser = common_parser("InvBert")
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

    branch = 'invbert'
    manager = get_manager({'app_name': args.defense,
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed})
    raw_datasets = load_unified_dataset(args.eval_task or args.task)

    common_basic_log()
    
    invbert = InvBert().load(branch=branch).configure(raw_datasets, train=False)
    eval_metric = invbert.eval(log=False)
    logger.info(f"{eval_metric}")