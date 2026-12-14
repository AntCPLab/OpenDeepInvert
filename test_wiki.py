
from datasets import load_dataset
from eia.data.glue import load_unified_dataset
from eia.utils import token_coverage

dataset = load_dataset("wikimedia/wikipedia", "20231101.en")
print(dataset)
print(dataset['train'][0])

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('roberta-base')

ds = load_unified_dataset('wiki')
n = 60000
print(f'Train coverage ({n}): ', token_coverage(ds['train'].select(range(n)), tok))