from accelerate.logging import get_logger

from eia.defenses.obfuslmp.defense import ObfusLMPlus, ObfusLMPlusConfig
from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, setup_gpus


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("ObfusLMPlus")
    parser.add_argument(
        "--shadow",
        type=int,
        help="this is a shadow model, and the option gives the shadow index (should be >= 1)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.1
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.99
    )
    # ObfusLM+ embedding-dim obfuscation (Section 4.4)
    parser.add_argument(
        "--k_star",
        type=int,
        default=10,
        help="ObfusLM+ cluster size for embedding-dim clustering (k*)."
    )
    parser.add_argument(
        "--beta_star",
        type=float,
        default=0.99,
        help="ObfusLM+ similarity threshold for embedding-dim clustering (β*)."
    )
    parser.add_argument(
        "--epsilon_star",
        type=float,
        default=3.0,
        help="ObfusLM+ DP noise for embedding-dim weight synthesis (ε*)."
    )
    args = parser.parse_args()

    assert args.shadow is None or args.shadow >= 1, 'shadow index must be no smaller than 1'
    # seed 0 is reserved and should not be used for a shadow
    # Set seed to the shadow index if seed is not specified in command
    if args.shadow is not None and args.seed == 0:
        args.seed = args.shadow

    return args


def main():
    args = parse_args()
    setup_gpus(args)

    branch = f'shadow-{args.shadow}' if args.shadow is not None else None
    app_name = f'obfuslmp-e{args.epsilon}'
    manager = get_manager({'app_name': app_name,
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers(branch=branch)

    raw_datasets = load_unified_dataset(args.task)

    common_training_log(len(raw_datasets['train']), args.batch, args.epochs)

    obf_config = ObfusLMPlusConfig(
        task=args.task,
        k=args.k,
        epsilon=args.epsilon,
        beta=args.beta,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        batch_size=args.batch,
        max_length=args.max_seq_length,
        k_star=args.k_star,
        beta_star=args.beta_star,
        epsilon_star=args.epsilon_star,
    )
    obfuscator = ObfusLMPlus(obf_config)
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

    manager.save_json(eval_metric, 'eval-results.json', branch=branch)
    manager.save_json(vars(args), 'run.json', branch=branch)
    obfuscator.save(branch=branch)


if __name__ == "__main__":
    main()
