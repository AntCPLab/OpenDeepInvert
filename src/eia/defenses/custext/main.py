from accelerate.logging import get_logger

from eia.defenses.custext.defense import Custext, CustextConfig
from eia.data.glue import load_unified_dataset
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_training_log, setup_gpus


logger = get_logger(__name__)


def parse_args():
    parser = common_parser("Custext")
    parser.add_argument(
        "--shadow",
        type=int,
        help="this is a shadow model, and the option gives the shadow index (should be >= 1)",
    )
    parser.add_argument(
        "--sensitive",
        type=float,
        default=0.9
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=3
    )
    parser.add_argument(
        "--k",
        type=int,
        default=20,
        help="The size of each cluster",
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
    manager = get_manager({'app_name': f'custext-e{args.epsilon}',
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': args.saved_epochs,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed}) \
                           .init_trackers(branch=branch)
    
    raw_datasets = load_unified_dataset(args.task)

    common_training_log(len(raw_datasets['train']), args.batch, args.epochs)
    
    obf_config = CustextConfig(
        task=args.task,
        sensitive_percentage=args.sensitive,
        epsilon=args.epsilon,
        k=args.k,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        batch_size=args.batch,
        max_length=args.max_seq_length,
        seed=args.seed
    )
    obfuscator = Custext(obf_config)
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
    # from transformers import AutoModel, AutoTokenizer
    # from eia.defenses.custext.defense import build_sensitive_tokens, sanitize, Sanitizer
    # from eia.data.preprocess import DatasetProcessor
    # import numpy as np
    # import pickle
    # import hashlib
    # from eia.utils.perf import processing_log
    # model_name = "roberta-base"
    # model = AutoModel.from_pretrained(model_name).to('cuda')
    # tokenizer = AutoTokenizer.from_pretrained(model_name)    
    # dataset = load_unified_dataset('sst2')['train']
    # # sensitive = build_sensitive_tokens(dataset, tokenizer, 0.9)
    # # sensitive_set = set(sensitive)
    # # filter_set = set(tokenizer.convert_tokens_to_ids(tokenizer.special_tokens_map.values()))
    # # prob_matrix = build_sanitization_matrix(model, sensitive, 3)
    # sanitizer = Sanitizer(model, 3, 20)
    # sanitizer.set_sensitive(build_sensitive_tokens(dataset, tokenizer, 0.9))
    # sanitizer.filter_set = set(tokenizer.convert_tokens_to_ids(tokenizer.special_tokens_map.values()))
    # # def _sanitize(sample):
    # #     return sanitize(sample, sensitive, sensitive_set, filter_set, prob_matrix, 0.3)
    # proc = DatasetProcessor(dataset.select(range(100)), 'prompt_only')
    # proc = proc.tokenize(tokenizer, verbose=True)
    # proc = proc.apply(sanitize, fn_kwargs={'sanitizer': sanitizer}, desc="Sanitizing")
    # dataloader = proc.finalize_dataloader(tokenizer, shuffle=False)
    # print("Sanitize done")
    # batch = next(iter(dataloader))
    # print(batch['input_ids'].shape)
    # print(batch['input_ids'][0])
    # print(batch['attention_mask'][0])
    # print(dataset[:5])
    # a = [tokenizer.decode(batch['input_ids'][i], skip_special_tokens=True) for i in range(5)]
    # print(a)
