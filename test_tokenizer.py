from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import numpy as np
import random
import torch

device = torch.device("cuda:6")

# model_name = "bert-base-uncased"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# vocabulary = tokenizer.get_vocab()
# print(f"Original vocabulary size: {len(vocabulary)}")

# shuffled_indices = np.random.permutation(len(vocabulary))

# batch_sent = [
#     "hide new secretions alice the parental units ",
#     "Paris is the capital of France.",
#     "The quick brown fox jumps over the lazy dog.",
#     "Transformers are changing natural language processing.",
# ]
# ob_tokenizer = ObfuscatedTokenizer(tokenizer)
# ob_tokenizer(batch_sent)

# rev_vocab = dict([(vocabulary[key], key) for key in vocabulary])
# print("0-th token: ", rev_vocab[0])

# x = tokenizer(batch_sent, padding=True, truncation=True)
# print(type(x['input_ids']))
# print(type(x['input_ids'][0]))
# print(x['input_ids'])


# from eia.utils.shuffled_tokenizer import ShuffledTokenizer
# permutation = np.random.permutation(len(vocabulary))
# sf_tokenizer = ShuffledTokenizer(tokenizer, permutation)
# x = sf_tokenizer(batch_sent, padding=True, truncation=True)
# print(x['input_ids'])


# tok = AutoTokenizer.from_pretrained('mistralai/Mistral-7B-v0.1')
# print(tok.vocab_size)
# tok = AutoTokenizer.from_pretrained('EleutherAI/gpt-j-6b')
# print(tok.vocab_size)

# from eia.attacks.omnimatcher.score_model import build_token_map

# tok_src = AutoTokenizer.from_pretrained('roberta-base')
# tok_dst = AutoTokenizer.from_pretrained('EleutherAI/gpt-j-6b')
# m = build_token_map('roberta-base', 'EleutherAI/gpt-j-6b')
# sent = 'If you want to win, you got to pay.'
# src_ids = tok_src(sent)['input_ids']
# dst_ids = m[src_ids]
# dst_sent = tok_dst.decode(dst_ids, skip_special_tokens=True)
# print(dst_sent)

# model = AutoModelForCausalLM.from_pretrained('EleutherAI/gpt-j-6b', dtype=torch.float16)

def tokenize(examples, tokenizer=None):
    return tokenizer(examples['prompt'])

from eia.data.glue import load_unified_dataset
tok = AutoTokenizer.from_pretrained('roberta-base')
dataset = load_unified_dataset('sst2')['train']
print('fp1: ', dataset._fingerprint)
print('len: ', len(dataset), ', type: ', type(dataset))
print(dataset)
tok_dat = dataset.map(tokenize, fn_kwargs={'tokenizer': tok}, batched=True, load_from_cache_file=False, desc='Tokenizing')
print('fp2: ', tok_dat._fingerprint)
print(tok_dat[:1])
print('len after: ', len(tok_dat))
