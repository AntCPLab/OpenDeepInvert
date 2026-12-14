from accelerate.logging import get_logger

from eia.data.glue import load_unified_dataset
from eia.attacks.invbert.attack import InvBert, InvBertConfig
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, setup_gpus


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
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="If passed, will try to denoise noisy embeddings before training for token inversion"
    )
    parser.add_argument(
        "--ood",
        type=int,
        default=0,
        help="The number of OOD samples. If > 0, will use wiki data as the OOD data for supervised training."
    )
    parser.add_argument(
        "--freeze",
        type=int,
        default=0,
        help="Number of bottom layers to freeze in the inversion model (compatible with LoRA, 0 means no freezing)"
    )

    parser.add_argument(
        "--nshadows",
        type=int,
        default=1,
        help="Number of shadow defenses to load (round-robin training across shadows).",
    )

    args = parser.parse_args()
    return args

if __name__ == "__main__":

    args = parse_args()
    setup_gpus(args)

    branch = f'invbert-{args.nshadows}sdw'
    if args.ood:
        branch += f'-ood{args.ood}'
    manager = get_manager({'app_name': args.defense,
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers(branch=branch)
    raw_datasets = load_unified_dataset(args.eval_task or args.task)
    if args.ood:
        ood_data = load_unified_dataset('wiki')
        raw_datasets['train'] = ood_data['train'].select(range(args.ood))

    common_training_log(len(raw_datasets['train']), args.batch, args.epochs)
    
    invbert_config = InvBertConfig(
        attacker_model_name=args.model,
        defense=args.defense,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        batch_size=args.batch,
        target_layer=args.target_layer,
        max_length=args.max_seq_length,
        denoise=args.denoise,
        freeze=args.freeze,
        n_shadows=args.nshadows,
    )
    starting_epoch = 0
    invbert = InvBert(invbert_config).load(args.model).configure(raw_datasets)

    eval_metric = {}
    invbert.max_k = 100
    invbert.add_topk_metric(100)
    if args.denoise:
        invbert.train_epoch_denoiser()
    for epoch in range(starting_epoch, args.epochs):
        invbert.train_epoch(epoch_id=epoch)
        eval_metric = invbert.eval(epoch_id=epoch)

        logger.info(f"epoch {epoch}: {eval_metric}")

        invbert.save_epoch(epoch, branch=branch)
    
    manager.end_training()

    manager.save_json(eval_metric, 'eval-results.json', branch=branch)
    manager.save_json(vars(args), 'run.json', branch=branch)
    invbert.save(branch=branch)