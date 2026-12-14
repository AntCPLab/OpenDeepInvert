from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from eia.data.glue import load_unified_dataset


ds = load_unified_dataset('email')
print(ds)
print(ds['train'][0])

