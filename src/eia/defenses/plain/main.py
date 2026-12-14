from accelerate.logging import get_logger

from eia.defenses.plain.defense import Plain, PlainConfig
from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, setup_gpus


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("Plain")
    parser.add_argument(
        "--shadow",
        type=int,
        help="this is a shadow model, and the option gives the shadow index (should be >= 1)",
    )
    args = parser.parse_args()

    assert args.shadow is None or args.shadow >= 1, 'shadow index must be no smaller than 1'
    if args.shadow is not None and args.seed == 0:
        args.seed = args.shadow

    return args


def main():
    args = parse_args()
    setup_gpus(args)

    branch = f'shadow-{args.shadow}' if args.shadow is not None else None
    manager = get_manager({'app_name': 'plain',
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers(branch=branch)
    
    raw_datasets = load_unified_dataset(args.task)

    common_training_log(len(raw_datasets['train']), args.batch, args.epochs)
    
    plain_config = PlainConfig(
        task=args.task,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        batch_size=args.batch,
        max_length=args.max_seq_length
    )
    plain = Plain(plain_config).load(model_name=args.model).configure(raw_datasets).hook_model()
    starting_epoch = 0
    if args.resume > 0:
        plain.load_epoch(args.resume)
        starting_epoch = args.resume

    eval_metric = {}
    if not args.notrain:
        for epoch in range(starting_epoch, args.epochs):
            plain.train_epoch(epoch_id=epoch)
            eval_metric = plain.eval(epoch_id=epoch)

            logger.info(f"epoch {epoch}: {eval_metric}")

            plain.save_epoch(epoch, branch=branch)
        manager.end_training()

    manager.save_json(eval_metric, 'eval-results.json', branch=branch)
    manager.save_json(vars(args), 'run.json', branch=branch)
    plain.save(branch=branch)
   

if __name__ == "__main__":
    main()