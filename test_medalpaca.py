from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from eia.data.glue import load_unified_dataset


ds = load_unified_dataset('medalpaca')
print(ds)
print(ds['train']['prompt'][0])
print(ds['train']['labels'][0])
