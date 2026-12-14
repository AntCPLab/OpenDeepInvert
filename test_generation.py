from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaForCausalLM, Qwen3_5ForCausalLM
import torch


raw_ds = load_dataset('yahma/alpaca-cleaned')
print(raw_ds)
print('train' in raw_ds)
print(raw_ds['train'][0])
tmp = raw_ds['train'].train_test_split(test_size=0.2, shuffle=True)
train_ds = tmp['train']
valid_test_ds = tmp['test']

valid_test = valid_test_ds.train_test_split(test_size=0.5)
valid_ds = valid_test['train']
test_ds = valid_test['test']

print('train: ', len(train_ds))
print('valid: ', len(valid_ds))
print('test: ', len(test_ds))

def build_prompt(example):
    # if example["input"]:
    #     prompt = f"<s>[INST] {example['instruction']}\n{example['input']} [/INST]"
    # else:
    #     prompt = f"<s>[INST] {example['instruction']} [/INST]"
    # example["prompt"] = prompt
    example['prompt'] = example['instruction'] + "\n" + example['input']
    return example

ds = train_ds.map(build_prompt, remove_columns=train_ds.column_names)

model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.float16,   
    device_map="auto"       
)
model.eval()
print('model device: ', model.device)
print("tokenizer.vocab_size =", tok.vocab_size)   # 128000
print("len(tokenizer)        =", len(tok))        # 128256
print("bos id:", tok.bos_token_id)                # 128000
print("eos id:", tok.eos_token_id)                # 128009
print('model emb: ', model.get_input_embeddings().weight.shape)
print('special tokens: ', tok.special_tokens_map)
print('additional special: ', tok.additional_special_tokens, "---", tok.additional_special_tokens_ids)
print('attn impl: ', model.config._attn_implementation)
print('device map: ', model.hf_device_map)

if tok.pad_token is None:
    tok.pad_token = tok.eos_token
    tok.pad_token_id = tok.eos_token_id
    model.config.pad_token_id = tok.pad_token_id

prompts = [ds[0]['prompt'], ds[1]['prompt'], ds[2]['prompt']]

prompt_ids = tok(prompts, return_tensors="pt", padding=True, max_length=128).to(model.device)
with torch.no_grad():
    out = model.generate(
        **prompt_ids,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.1
    )
full_text = tok.decode(out[0], skip_special_tokens=True)
prediction = full_text[len(ds[0]["prompt"]):].strip()

print('prompt: ', ds[0]["prompt"])
print('answer: ', prediction)
print('tokenize prompt: ', [tok.tokenize(prompt) for prompt in prompts])
print('tokenize prompt: ', tok(prompts, padding=True, max_length=64))
print('special tokens: ', tok.special_tokens_map)
print('special tokens ids: ', tok.convert_tokens_to_ids(tok.special_tokens_map.values()))
print("extended speical: ", tok.special_tokens_map_extended)