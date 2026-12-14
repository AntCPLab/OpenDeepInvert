
import os

# Have to set this to avoid a memory bug for using sklean's KMeans clustering
os.environ["OPENBLAS_NUM_THREADS"] = "64"
os.environ["OMP_NUM_THREADS"] = "64"
os.environ["MKL_NUM_THREADS"] = "64"


from accelerate.logging import get_logger
from transformers import (
    AutoConfig,
)
from eia.defenses.textobfuscator.defense import TextObfuscator, TextObfuscatorConfig
from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, setup_gpus


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("Text Obfuscator")
    parser.add_argument(
        "--target_layer",
        type=int,
        default=3
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1
    )
    # CenterLoss
    parser.add_argument(
        "--w_cluster_away",
        type=float,
        default=0.1
    )
    parser.add_argument(
        "--w_cluster_close",
        type=float,
        default=0.5
    )
    parser.add_argument(
        "--cluster_num",
        default=100,
        type=int,
    )
    args = parser.parse_args()

    return args


def main():
    args = parse_args()
    setup_gpus(args)
    
    manager = get_manager({'app_name': f'textobfuscator-e{args.epsilon}',
                           'model_name': args.model,
                           'task': args.task, 
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers()

    raw_datasets = load_unified_dataset(args.task)

    common_training_log(len(raw_datasets['train']), args.batch, args.epochs)
    
    obf_config = TextObfuscatorConfig(
        # model_config=AutoConfig.from_pretrained(args.model),
        task=args.task,
        eps=args.epsilon,
        cluster_num=args.cluster_num,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        batch_size=args.batch,
        target_layer=args.target_layer,
        w_cluster_close=args.w_cluster_close,
        w_cluster_away=args.w_cluster_away,
        max_length=args.max_seq_length
    )
    obfuscator = TextObfuscator(obf_config)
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