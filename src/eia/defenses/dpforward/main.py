
from accelerate.logging import get_logger
from transformers import (
    AutoConfig,
)
from eia.defenses.dpforward.defense import DPForward, DPForwardConfig
from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, setup_gpus


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("DPForward")
    parser.add_argument(
        "--target_layer",
        type=int,
        default=3
    )
    parser.add_argument(
        "--epsilon",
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
    
    manager = get_manager({'app_name': f'dpforward-e{args.epsilon}',
                           'model_name': args.model,
                           'task': args.task, 
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers()

    raw_datasets = load_unified_dataset(args.task)

    common_training_log(len(raw_datasets['train']), args.batch, args.epochs)
    
    obf_config = DPForwardConfig(
        task=args.task,
        eps=args.epsilon,
        delta=args.delta,
        norm_c=args.norm_c,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        batch_size=args.batch,
        target_layer=args.target_layer,
        max_length=args.max_seq_length
    )
    obfuscator = DPForward(obf_config)
    obfuscator.load(model_name=args.model).configure(raw_datasets).hook_model()
    starting_epoch = 0
    if args.resume > 0:
        obfuscator.load_epoch(args.resume)
        starting_epoch = args.resume

    eval_metric = {}
    if not args.notrain:
        for epoch in range(starting_epoch, args.epochs):
            obfuscator.train_epoch(epoch_id=epoch)
            eval_metric = obfuscator.eval(epoch_id=epoch)

            logger.info(f"epoch {epoch}: {eval_metric}")

            obfuscator.save_epoch(epoch)
        
        manager.end_training()

    manager.save_json(eval_metric, 'eval-results.json')
    manager.save_json(vars(args), 'run.json')
    obfuscator.save()
   

if __name__ == "__main__":
    main()

    # from eia.defenses.dpforward.defense import matrix_gaussian_noise
    # noise_factor = matrix_gaussian_noise(8, 1e-5, 1)
    # print("noise factor: ", noise_factor)