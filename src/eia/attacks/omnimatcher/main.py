from accelerate.logging import get_logger
from datasets import concatenate_datasets
from eia.data.glue import load_unified_dataset
from eia.attacks.omnimatcher.attack import OmniMatcher, OmniMatcherConfig
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, setup_gpus


logger = get_logger(__name__)

def parse_args():
    parser = common_parser("OmniMatcher")
    parser.add_argument(
        "--defense",
        type=str,
        help="The defense to attack.",
    )
    parser.add_argument(
        "--nshadows",
        type=int,
        default=1,
        help="Specify the number of shadows to use."
    )
    parser.add_argument(
        "--unsupervised_ratio",
        type=str,
        default='auto',
        help="The ratio of unsupervised training steps, 'auto' or a float"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.999,
        help="The EMA syncing weight"
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.3,
        help="The variance of noise for generating noisy views"
    )
    parser.add_argument(
        "--mask_prob",
        type=float,
        default=0.3,
        help="The masking probability for generating noisy views"
    )
    parser.add_argument(
        "--strong_factor",
        type=float,
        default=1.5,
        help="The multiplicative noise factor to generate a strongly augmented view"
    )
    parser.add_argument(
        "--noisy_supervised",
        type=int,
        default=1,
        help="Whether to use noisy view in supervised training, 1 for 'yes', 0 for 'no'"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default='mixed',
        help="The training strategy"
    )
    parser.add_argument(
        "--target_layer",
        type=int,
        default=3,
        help="-1 for word embedding, or an integer >= 0 for a hidden state layer"
    )
    parser.add_argument(
        "--denoise",
        type=str,
        default=None,
        help="If passed, will try to denoise noisy embeddings before training for token inversion"
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=0,
        help="Whether use beam search to improve top 1 match. Disabled when set to 0."
    )
    parser.add_argument(
        "--candidate_size",
        type=int,
        default=10,
        help="Only used when beam search is enabled. Specify the # of candidates to consider for each token."
    )

    parser.add_argument(
        "--ood",
        type=int,
        default=0,
        help="The number of OOD samples. If > 0, will use wiki data as the OOD data for supervised training."
    )

    parser.add_argument(
        "--unlabeled",
        type=str,
        default='all',
        help="The unlabeled data, 'all', 'iid', 'val', 'valtest', 'testn'"
    )

    parser.add_argument(
        "--unlabeled_test_n",
        type=int,
        default=0,
        help="When --unlabeled='testn', use the first n samples from the test set as unlabeled data."
    )

    parser.add_argument(
        "--warmup_sup_epochs",
        type=int,
        default=0,
        help="The number of epochs for supervised training before starting mixed training."
    )
    parser.add_argument(
        "--finetune_epochs",
        type=int,
        default=0,
        help="The number of epochs for unsupervised training on target dataset after mixed training."
    )

    parser.add_argument(
        "--epoch_len_type",
        type=str,
        default='combined',
        help="How to configure the epoch length, 'combined', 'labeled' or 'unlabeled'"
    )

    args = parser.parse_args()
    if args.unsupervised_ratio != 'auto':
        args.unsupervised_ratio = float(args.unsupervised_ratio)
    return args

if __name__ == "__main__":

    args = parse_args()
    setup_gpus(args)

    branch = f'omnimatcher-tl{args.target_layer}-{args.strategy}-{args.nshadows}sdw-sig{args.sigma}-msk{args.mask_prob}-unsup{args.unsupervised_ratio}-el{args.epoch_len_type}-ul{args.unlabeled}-sf{args.strong_factor}'
    if args.denoise is not None:
        branch += f'-{args.denoise}'
    if args.warmup_sup_epochs > 0:
        branch += f'-warm{args.warmup_sup_epochs}'
    if args.finetune_epochs > 0:
        branch += f'-ft{args.finetune_epochs}'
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
        raw_datasets['labeled_train'] = ood_data['train'].select(range(args.ood))
    else:
        raw_datasets['labeled_train'] = raw_datasets['train']
    
    if args.unlabeled == 'all':
        raw_datasets['unlabeled_train'] = concatenate_datasets([raw_datasets['train'], raw_datasets['validation'], raw_datasets['test']])
    elif args.unlabeled == 'iid':
        n = len(raw_datasets['train'])
        raw_datasets['unlabeled_train'] = concatenate_datasets([raw_datasets['train'].select(range(n//2)), raw_datasets['validation'], raw_datasets['test']])
        raw_datasets['labeled_train'] = raw_datasets['train'].select(range(n//2+1, n))
    elif args.unlabeled == 'val':
        raw_datasets['unlabeled_train'] = raw_datasets['validation']
    elif args.unlabeled == 'valtest':
        raw_datasets['unlabeled_train'] = concatenate_datasets([raw_datasets['validation'], raw_datasets['test']])
    elif args.unlabeled == 'testn':
        raw_datasets['unlabeled_train'] = raw_datasets['test'].select(range(args.unlabeled_test_n))

    common_training_log(len(raw_datasets['labeled_train']), args.batch, args.epochs)
    
    omnimatcher_config = OmniMatcherConfig(
        attacker_model_name=args.model,
        defense=args.defense,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        unsupervised_ratio=args.unsupervised_ratio,
        batch_size=args.batch,
        target_layer=args.target_layer,
        n_shadows=args.nshadows,
        alpha=args.alpha,
        mask_prob=args.mask_prob,
        sigma=args.sigma,
        strong_factor=args.strong_factor,
        noisy_supervised=args.noisy_supervised,
        max_length=args.max_seq_length,
        strategy=args.strategy,
        denoise=args.denoise,
        warmup_sup_epochs=args.warmup_sup_epochs,
        epoch_len_type=args.epoch_len_type,
        finetune_epochs=args.finetune_epochs
    )
    omnimatcher = OmniMatcher(omnimatcher_config).load(model_name=args.model).configure(raw_datasets)
    starting_epoch = 0
    if args.resume > 0:
        omnimatcher.load_epoch(args.resume, branch=branch)
        starting_epoch = args.resume + 1
    eval_metric = {}
    omnimatcher.max_k = 500
    omnimatcher.add_topk_metric(100) 
    omnimatcher.add_topk_metric(500)
    omnimatcher.train_denoiser()
    for epoch in range(starting_epoch, args.epochs):
        omnimatcher.train_epoch(epoch_id=epoch)
        eval_metric = omnimatcher.eval(epoch_id=epoch)

        logger.info(f"epoch {epoch}: {eval_metric}")

        omnimatcher.save_epoch(epoch, branch=branch)
    
    manager.end_training()

    manager.save_json(eval_metric, 'eval-results.json', branch=branch)
    manager.save_json(vars(args), 'run.json', branch=branch)
    omnimatcher.save(branch=branch)