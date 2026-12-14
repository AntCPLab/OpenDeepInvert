from accelerate.logging import get_logger

from eia.data.glue import load_unified_dataset
from eia.attacks.invbert.attack import InvBert
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_basic_log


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

    branch = 'invbert'
    manager = get_manager({'app_name': args.defense,
                           'model_name': args.model,
                           'task': args.task,
                           'output_base_dir': args.output_dir,
                           'saved_epochs': 3,
                           'gradient_acc': args.gradient_acc,
                           'seed': args.seed})
    raw_datasets = load_unified_dataset(args.eval_task or args.task)

    common_basic_log()
    
    invbert = InvBert().load(branch=branch).configure(raw_datasets)
    max_n = 8
    batch = next(iter(invbert.eval_dataloader))[:max_n]
    batch['hidden_states'], _ = invbert.real_defense.defend(batch)[:2]
    batch['sanitized_input_ids'] = batch['input_ids']
    batch['input_ids'] = batch['original_input_ids']
    valid_ids = (batch['attention_mask']!=0)
    res = invbert.attack(batch['hidden_states'], batch['attention_mask'])
    print('batch: ', batch['hidden_states'].shape)
    print('res: ', res.shape)
    
    recovered = res[:, :, 0]    # [B, L]
    recovered[valid_ids==0] = invbert.tokenizer.pad_token_id
    recovered_sents = [invbert.tokenizer.decode(item, skip_special_tokens=True) for item in recovered]
    original_sents = [invbert.tokenizer.decode(item, skip_special_tokens=True) for item in batch['input_ids']]

    print(f"{'='*60}")
    for i in range(len(original_sents)):
        print(f"\n--- sample {i+1} ---")
        print("original : ", original_sents[i])
        print("recovered: ", recovered_sents[i])
    print(f"\n{'='*60}")