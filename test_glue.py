import math
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BertForMaskedLM, BertTokenizerFast

from eia.data.glue import load_unified_dataset
from eia.attacks.omnimatcher.text_nll import nll_batch, nll_single


# TASK = "qnli"
TASK = "sst2"

# will be downloaded to ~/.cache/huggingface/datasets
raw_datasets = load_unified_dataset(TASK)
print(raw_datasets)
print(raw_datasets[0])
print('train: ', len(raw_datasets['train']), ', val: ', len(raw_datasets['validation']), ', eval: ', len(raw_datasets['test']))


model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenized = tokenizer(raw_datasets[0]['text'])
print(tokenized)
vocabulary = tokenizer.get_vocab()
rev_vocab = dict([(vocabulary[key], key) for key in vocabulary])
print([rev_vocab[i] for i in tokenized['input_ids']])

# bert MLM loss
device = torch.device("cuda:4")
model = BertForMaskedLM.from_pretrained(model_name).to(device)

sentence = raw_datasets[0]['text']
print(sentence)
sentence = "hide new secretions from the parental units "

nll = nll_single(sentence, tokenizer, model, device)
print(f'Sentence nll: {nll: .4f}')

batch_sent = [
    "hide new secretions from the parental units ",
    "Paris is the capital of France.",
    "The quick brown fox jumps over the lazy dog.",
    "Transformers are changing natural language processing.",
]
nll = nll_batch(batch_sent, tokenizer, model, device=device)
print(f'Sentence nll: ', nll)