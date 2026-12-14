from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from datasets import load_dataset

from eia.attacks.omnimatcher.beam import beam_search


model_name = "gpt2"
# model_name = "roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto').eval()

print("special tokens: ", tokenizer.special_tokens_map)
print("bos_token_id: ", tokenizer.bos_token_id)
print('eos_token_id: ', tokenizer.eos_token_id)

tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.pad_token = tokenizer.eos_token
pad_token_id = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id

if getattr(model.config, 'pad_token_id', None) is None:
    model.config.pad_token_id = pad_token_id

B = 16
ds = load_dataset('glue', 'sst2')['train'][:B]['sentence']
print(ds)
input_ids = tokenizer(ds, return_tensors='pt', padding=True)['input_ids']
print(input_ids.shape)

tokenizer_rob = AutoTokenizer.from_pretrained('roberta-base')
print('roberta tokenized: ', tokenizer_rob.tokenize(ds[0]))
print('gpt tokenized: ', tokenizer.tokenize(ds[0]))
print('roberta tokenized ids: ', tokenizer_rob(ds[0]))
print('gpt tokenized ids: ', tokenizer(ds[0]))


# Suppose we have candidates B, L, 10
B, L = input_ids.shape
K = 10
cand_tokens = torch.randint(low=0, high=tokenizer.vocab_size, size=(B, L, K))
rand_idx = torch.randint(low=0, high=K, size=(B, L)).unsqueeze(-1)
cand_tokens = cand_tokens.scatter(dim=2, index=rand_idx, src=input_ids.unsqueeze(-1))

best = beam_search(
    model,
    cand_tokens,
    beam_size=20,
)
print(best.shape)  # (B, L)
sentences = [tokenizer.decode(item, skip_special_tokens=True) for item in best]
print(sentences)