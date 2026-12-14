
from accelerate.logging import get_logger
from transformers import (
    AutoConfig,
)
from eia.defenses.dpforward.defense import DPForward, DPForwardConfig
from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_basic_log, setup_gpus


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("DPForward")
    parser.add_argument(
        "--target_layer",
        type=int,
        default=3
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=8
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=1e-5
    )
    parser.add_argument(
        "--norm_c",
        type=float,
        default=1.0
    )
    args = parser.parse_args()

    return args


def main():
    args = parse_args()
    setup_gpus(args)
    
    manager = get_manager({'app_name': 'dpforward',
                           'model_name': args.model,
                           'task': args.task, 
                           'output_base_dir': args.output_dir,
                           'saved_epochs': 3,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers()

    raw_datasets = load_unified_dataset(args.task)

    common_basic_log()
    
    obfuscator = DPForward().load().configure(raw_datasets).hook_model()
    eval_metric = obfuscator.eval()
    logger.info(f"{eval_metric}")


if __name__ == "__main__":
    main()

    # from eia.defenses.dpforward.defense import matrix_gaussian_noise
    # noise_factor = matrix_gaussian_noise(8, 1e-5, 1)
    # print("noise factor: ", noise_factor)