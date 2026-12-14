
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed, ProjectConfiguration
from datetime import datetime
from datasets import Dataset
from tqdm import tqdm

# `-100` in the labels means ignoring its prediction (and hence ignoring its loss and gradient)
IGNORE_ID = -100

def word_filter(ids, filter_list):
    """
    Return an object that has the same shape as `ids`.
    Each position is set to `True` if its corresponding element in `ids` is contained in `filter_list`.
    """
    allow_token_ids = (ids == filter_list[0])
    for item in filter_list:
        allow_token_ids = allow_token_ids | (ids == item)
    return allow_token_ids

def split_weight_decay_group(model):
    """
    Experience from Transformer training community: Split weights in two groups, one with weight decay and the other not.
    """
    no_decay = ["bias", "LayerNorm.weight"]
    grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    return grouped_parameters

def freeze(model):
    for p in model.parameters():
        p.requires_grad = False

def freeze_before_layer(base_model, layer_idx):
    for idx, layer in enumerate(base_model.encoder.layer):
            if idx < layer_idx:
                for p in layer.parameters():
                    p.requires_grad = False

def unfreeze_layer(base_model, layer_idx):
    if isinstance(layer_idx, int):
        layer_idx = [layer_idx]
    for id in layer_idx:
        layer = base_model.encoder.layer[id]
        for p in layer.parameters():
            p.requires_grad = True
                

def expand_to_dense(sparse_mat, sparse_idx):
    n = sparse_mat.shape[0]
    mat = torch.zeros([n, n], dtype=sparse_mat.dtype, device=sparse_mat.device)
    mat[torch.arange(n), sparse_idx.T] = sparse_mat.T
    return mat


def get_max_grad(model):
    with torch.no_grad():
        max_grad = max(
            p.grad.abs().max().item()           
            for p in model.parameters()
            if p.grad is not None         
        )
    return max_grad

def check_grad_nan(model):
    flag = True
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
            print(f"!!! gradient of {name} contains NaN/Inf")
            flag = False
    return flag

def get_layer_max_hidden(outs, layer):
    hidden = outs.hidden_states[layer]
    return hidden.abs().max()

@torch.no_grad
def get_max_hidden(outs):
    current_max = 0
    for i in range(len(outs.hidden_states)):
        x = get_layer_max_hidden(outs, i).cpu().numpy()
        current_max = max(x, current_max)
    return current_max


@torch.no_grad
def get_all_layers_max_hidden(outs):
    res = []
    for i in range(len(outs.hidden_states)):
        x = get_layer_max_hidden(outs, i).cpu().numpy().item()
        res.append(x)
    return res


def check_param_nan(model):
    flag = True
    for name, p in model.named_parameters():
        if torch.isnan(p.data).any() or torch.isinf(p.data).any():
            print(f"!!! param {name} contains NaN/Inf")
            flag = False
    return flag


def get_max_param(model):
    max_param = max(
        p.data.abs().max().item()
        for p in model.parameters()
    )
    return max_param


def check_optimizer_nan(optimizer):
    flag = True
    for k, v in optimizer.state.items():
        if isinstance(v, torch.Tensor) and (torch.isnan(v).any() or torch.isinf(v).any()):
            print("!!! optimizer state", k, "contains NaN/Inf")
            flag = False
    return flag


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def flat_special_tokens(tokenizer):
    flat_special_tokens = set()
    for key, val in tokenizer.special_tokens_map.items():
        if isinstance(val, list):
            flat_special_tokens.update(val)
        else:
            flat_special_tokens.add(val)
    flat_special_ids = list(tokenizer.convert_tokens_to_ids(flat_special_tokens)) # special
    return flat_special_ids


def extended_special_tokens(tokenizer):
    specified_special_ids = set(flat_special_tokens(tokenizer)) # special
    reserved_ids = set(range(tokenizer.vocab_size, len(tokenizer)))  # reserved (sometimes pad to multiple of 64 for conveniece)
    
    extended = list(specified_special_ids | reserved_ids)
    return extended


def ensure_special_tokens(tokenizer, model=None, pad=True, mask=True):
    if pad and tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
        if model is not None:
            model.config.pad_token_id = tokenizer.pad_token_id
    if mask and tokenizer.mask_token is None:
        tokenizer.add_special_tokens({'mask_token': '<|mask|>'})
        if model is not None:
            model.config.mask_token_id = tokenizer.mask_token_id
    
    if model is not None:
        model.resize_token_embeddings(len(tokenizer))


    # reserved_ids = set(range(tokenizer.vocab_size, len(tokenizer)))
    # special_ids = set(tokenizer.convert_tokens_to_ids(tokenizer.special_tokens_map.values()))
    # unused_ids = reserved_ids - special_ids
    # if pad and tokenizer.pad_token is None:
    #     if len(unused_ids) > 0:
    #         pad_
    #     tokenizer.pad_token = tokenizer.eos_token
    #     tokenizer.pad_token_id = tokenizer.eos_token_id
    #     model.config.pad_token_id = tokenizer.eos_token_id
    # if mask and tokenizer.mask_token is None:
    #     if len(unused_ids) == 0:
    #         raise ValueError("No unused ids to reserve for mask token")
    #     unused_ids = sorted(list(unused_ids))
    #     # [TODO] We use the last unused id, hopefully it doesn't have special meaning. This needs
    #     # to be double-checked after setting, because some special ids are not registered in the tokenizer
    #     # and appear in the `reserved_ids`, and we may not want to use those as our mask token.
    #     tokenizer.mask_token = tokenizer.convert_ids_to_tokens(unused_ids[-1])
    #     tokenizer.mask_token_id = unused_ids[-1]
    #     model.config.mask_token_id = tokenizer.mask_token_id


def token_coverage(dataset: Dataset, tokenizer):
    pro_bar = tqdm(range(len(dataset)), desc="Computing token coverage")
    all_tokens = set()
    for sample in dataset:
        text = sample['prompt']
        if isinstance(text, str):
            tokens = tokenizer.tokenize(text, max_length=128, truncation=True)
        elif isinstance(text, list):
            tokens = []
            for word in text:
                tokens.extend(tokenizer.tokenize(word))
        else:
            raise ValueError(f"Unknown type: {type(text)}")
        all_tokens.update(tokens)
        pro_bar.update(1)
    print(f"Converage {len(all_tokens)} / {len(tokenizer)} = {len(all_tokens)/len(tokenizer)}")


def count_params(module, tag):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print(f"{tag} Total params:     {total:,}")
    print(f"{tag} trainable params: {trainable:,}")
    return total, trainable