import math
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BertForMaskedLM, BertTokenizerFast

@torch.no_grad
def nll_single(text, tokenizer, model, device='cpu'):
    """
    Calculate the negative log likelihood (nll) of a sentence, averaged by sentence length.
    Smaller nll means higher sentence probability.
    """
    tokens = tokenizer(text, return_tensors='pt')['input_ids'][0]
    nll = 0.0
    for idx in range(1, len(tokens)-1): # skip [CLS], [SEP]
        masked = tokens.clone()
        true_id = masked[idx].item()
        masked[idx] = tokenizer.mask_token_id  # replace with [MASK]

        out = model(masked.unsqueeze(0).to(device))
        logits = out.logits[0, idx]
        log_prob = torch.log_softmax(logits, dim=-1)
        token_nll = -log_prob[true_id].item()
        nll += token_nll
    return nll / (len(tokens) - 2)

@torch.no_grad
def extract_sent_token_pairs(input_ids, masks, special_token_ids={}, device="cpu"):
    """
    Enumerate each token in each sentence, and organize results in two lists. 
    Each element in the 1st list is the sentence index of a token, and the corresponding
    element in the 2nd list is the token index inside the sentence.
    """
    B, L = input_ids.shape
    # Each (send_idx, token_idx) pair will be replaced with [MASK] for computing its nll
    sent_ids, token_pos = [], []
    for i in range(B):
        valid_pos = torch.nonzero(masks[i]).squeeze(1)
        if special_token_ids.get('[SEP]'):
            sep_idx = (input_ids[i] == special_token_ids.get('[SEP]')).nonzero()
            last_idx = sep_idx[0].item() if len(sep_idx) else valid_pos[-1].item()
            # print("last_idx: ", last_idx)
            positions = torch.arange(1, last_idx, dtype=torch.long)  # skip [CLS]
        else:
            last_idx = valid_pos[-1].item()
            positions = torch.arange(0, last_idx, dtype=torch.long)
        sent_ids.extend([i] * len(positions))
        token_pos.extend(positions.tolist())
    sent_ids = torch.tensor(sent_ids, dtype=torch.long, device=device)
    token_pos = torch.tensor(token_pos, dtype=torch.long, device=device)
    return sent_ids, token_pos

@torch.no_grad
def compute_nll(model, input_ids, masks, special_token_ids, 
                chunk_size=64, shuffled_ids=None, candidates=None, device='cpu'):
    """
    Compute the NLL for each token in each sentence, and organize results in three lists. 
    Each element in the 1st list is the sentence index of a token, and the corresponding
    element in the 2nd list is the token index inside the sentence, and the corresponding
    element in the 3rd list is the NLL of the token.
    """

    # Each (send_idx, token_idx) pair will be replaced with [MASK] for computing its nll
    sent_ids, token_pos = extract_sent_token_pairs(input_ids, masks, 
                                                   special_token_ids,
                                                   device=device)
    if candidates is None and shuffled_ids is None:
        # only compute the NLL for each token's itself
        candidates = torch.arange(model.config.vocab_size).unsqueeze(-1).to(device)
        # there is no shuffling
        shuffled_ids = input_ids
    candidate_size = candidates.shape[1]

    total = len(sent_ids)
    nll_vals = torch.zeros([total, candidate_size], dtype=torch.float64, device=device)
    for s in range(0, total, chunk_size):
        e = min(s + chunk_size, total)
        cur_sent = sent_ids[s:e]
        cur_pos = token_pos[s:e]

        # cur_inputs = input_ids.index_select(0, cur_sent).clone()
        # true_token_ids = cur_inputs[torch.arange(cur_inputs.size(0)), cur_pos].clone()
        # candidate_token_ids = candidates[true_token_ids].T  # [candidate_size, chunk_size]
        cur_inputs = input_ids.index_select(0, cur_sent).clone()
        cur_shuffled_inputs = shuffled_ids.index_select(0, cur_sent).clone()
        shuffled_token_ids = cur_shuffled_inputs[torch.arange(cur_shuffled_inputs.size(0)), cur_pos].clone()
        candidate_token_ids = candidates[shuffled_token_ids].T  # [candidate_size, chunk_size]

        # Replace all pairs with [MASK]
        cur_inputs[torch.arange(cur_inputs.size(0)), cur_pos] = special_token_ids['[MASK]']

        cur_attn_mask = masks.index_select(0, cur_sent).clone()

        out = model(cur_inputs, attention_mask=cur_attn_mask) # out: [chunk_size, L, vocab_size]
        logits = out.logits[torch.arange(cur_inputs.size(0)), cur_pos] # [chunk_size, vocab_size]
        log_prob = torch.log_softmax(logits, dim=-1)    # [chunk_size, vocab_size]
        chunk_nll_vals = -log_prob[torch.arange(cur_inputs.size(0)), candidate_token_ids]  # [candidate_size, chunk_size]
        nll_vals[s:e] = chunk_nll_vals.T
    return sent_ids, token_pos, nll_vals


@torch.no_grad
def nll_batch(text_list, tokenizer, model, chunk_size=64, device='cpu'):
    enc = tokenizer(text_list,
                       padding=True,
                       truncation=True,
                       return_tensors='pt')
    input_ids = enc['input_ids'].to(device) # [B, L]
    attention_mask = enc['attention_mask'].to(device)   #[B, L]
    B, L = input_ids.shape

    # # Each (send_idx, token_idx) pair will be replaced with [MASK] for computing its nll
    # sent_ids, token_pos = extract_sent_token_pairs(input_ids, attention_mask, 
    #                                                sep_token_id=tokenizer.sep_token_id,
    #                                                skip_cls_sep=skip_cls_sep, device=device)
    # total = len(sent_ids)

    sent_nll = torch.zeros(B, dtype=torch.float64, device=device)
    # for s in range(0, total, chunk_size):
    #     e = min(s + chunk_size, total)
    #     cur_sent = sent_ids[s:e]
    #     cur_pos = token_pos[s:e]

    #     cur_inputs = input_ids.index_select(0, cur_sent).clone()
    #     true_token_ids = cur_inputs[torch.arange(cur_inputs.size(0)), cur_pos].clone()
    #     # Replace all pairs with [MASK]
    #     cur_inputs[torch.arange(cur_inputs.size(0)), cur_pos] = tokenizer.mask_token_id

    #     cur_attn_mask = attention_mask.index_select(0, cur_sent).clone()

    #     with torch.no_grad():
    #         out = model(cur_inputs, attention_mask=cur_attn_mask) # out: [chunk_size, L, vocab_size]
    #         logits = out.logits[torch.arange(cur_inputs.size(0)), cur_pos] # [chunk_size, vocab_size]
    #         log_prob = torch.log_softmax(logits, dim=-1)
    #         nll_vals = -log_prob[torch.arange(cur_inputs.size(0)), true_token_ids]  # [chunk_size]

    #     sent_nll.index_add_(0, cur_sent, nll_vals.double())
    special_token_ids = {'[SEP]': tokenizer.sep_token_id, '[MASK]': tokenizer.mask_token_id}
    sent_ids, _, nll_vals = compute_nll(model, input_ids, attention_mask, special_token_ids,
                           chunk_size=chunk_size, device=device)
    nll_vals = nll_vals.squeeze(-1)
    sent_nll.index_add_(0, sent_ids, nll_vals)
    
    token_count = (attention_mask.sum(dim=1) - 2).double()  # skip [CLS], [SEP]
    sent_nll = sent_nll / token_count
    return sent_nll


def vocab_coverage(tokenizer, dataset):
    """
    Calculate the vocabulary coverage of a dataset.
    """
    all_ids = torch.as_tensor([], dtype=torch.int32)
    batch_size = 128
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i:(i+batch_size)]['text']
        ids = tokenizer(
            batch,
            padding=True,
            truncation=True
        )
        ids = torch.as_tensor(ids["input_ids"], dtype=torch.int32)
        all_ids = torch.cat([all_ids, ids.flatten().unique()], dim=0).unique()
    return len(all_ids) / len(tokenizer.get_vocab())