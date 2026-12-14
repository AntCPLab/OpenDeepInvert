
import datasets
from datasets import load_dataset

from eia.utils import token_coverage
from eia.data.glue import load_unified_dataset

ds = load_dataset('lhoestq/conll2003')
# ds = load_dataset('glue', 'sst2')
print(ds['train'][0])
print(ds['train'][1])
print(ds['train'].features)
print(ds['train'].features['ner_tags'])
print(isinstance(ds['train'].features['ner_tags'], datasets.Sequence))
print(isinstance(ds['train'].features['ner_tags'], datasets.List))
print(isinstance(ds['train'].features['ner_tags'].feature, datasets.ClassLabel))

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('roberta-base', add_prefix_space=True)
print(tok.tokenize(ds['train'][0]['tokens'], is_split_into_words=True))
print(tok(ds['train'][0]['tokens'], is_split_into_words=True))
enc = tok(ds['train'][0]['tokens'], is_split_into_words=True)
print(enc.word_ids())

ds = load_unified_dataset('conll2003')
print('Train coverage: ', token_coverage(ds['train'], tok))
# print('All coverage: ', token_coverage(ds['train'], tok))

# tok = AutoTokenizer.from_pretrained('bert-base-uncased', add_prefix_space=True)
# print(tok.tokenize(ds['train'][0]['tokens'], is_split_into_words=True))
# print(tok(ds['train'][0]['tokens'], is_split_into_words=True))

