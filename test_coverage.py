from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, RobertaTokenizerFast

from eia.utils import token_coverage

# dataset = load_dataset("wikimedia/wikipedia", "20231101.en")
# print(dataset)
# ds = dataset['train'].select(range(70000))
# ds = ds.rename_column('text', 'prompt')


dataset = load_dataset("glue", "sst2")
print(dataset)
ds = concatenate_datasets([dataset['train'], dataset['validation'], dataset['test']])
ds = ds.rename_column('sentence', 'prompt')


tok = AutoTokenizer.from_pretrained('roberta-base')

token_coverage(ds, tok)