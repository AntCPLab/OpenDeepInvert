

from datasets import load_dataset

ds = load_dataset('ag_news')
print(ds)
print(ds['train'].features)
print(ds['train'][0])
maxlen = 0
for record in ds['train']['text']:
    maxlen = max(maxlen, len(record))

print('max length: ', maxlen)

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('bert-base-uncased')

def tokenize(sample, tok):
    return tok(sample['text'])

ds_tok = ds['train'].map(tokenize, fn_kwargs={'tok': tok}, desc='Tokenizing')

maxlen = 0
for record in ds_tok['input_ids']:
    maxlen = max(maxlen, len(record))

print('max length: ', maxlen)