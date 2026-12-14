import math
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BertForMaskedLM, BertTokenizerFast, AutoConfig, RobertaForSequenceClassification, LlamaForCausalLM

from eia.data.glue import load_unified_dataset
from eia.attacks.omnisolver.text_nll import vocab_coverage
from eia.utils.metrics import rougel



# device = torch.device("cuda:7")

# model_name = "bert-base-uncased"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# vocabulary = tokenizer.get_vocab()

# TASK = "qnli"
# # TASK = "sst2"
# raw_dataset = load_unified_dataset(TASK)


# print(vocab_coverage(tokenizer, raw_dataset))


# result = rougel(['the cat sat on the mat', 'the cat sat on the mat'], ['the cat is sitting on the mat', 'the cat sat on the mat'])
# print(result)


from transformers import RobertaModel, RobertaTokenizer, RobertaForSequenceClassification, RobertaTokenizerFast
# import torch
# 
tok = RobertaTokenizer.from_pretrained("roberta-base")
tok = RobertaTokenizer("dfs", "fds")
# mdl = RobertaModel.from_pretrained("roberta-base")

# batch = tok("Hello world", return_tensors="pt")

# out = mdl(**batch, output_hidden_states=True, return_dict=True)
# # mdl.config.output_hidden_states = True
# # out = mdl(**batch)

# print(type(mdl))
# print(type(out))
# print(type(out.hidden_states))         # tuple
# print(len(out.hidden_states))          # 13  (embeddings + 12 encoder layers)
# print(out.hidden_states[0].shape)      # torch.Size([1, seq_len, 768]) 
# print(out.hidden_states[-1].shape)     # torch.Size([1, seq_len, 768]) 

# from transformers import AutoConfig
# from defenses.textobfuscator.defense import TextObfuscatorConfig

# config = TextObfuscatorConfig(
#     model_config=AutoConfig.from_pretrained("bert-base-uncased"),
#     eps=0.5,
#     cluster_num=1
# )
# print(config.eps)
# print(config.hidden_size)
# print(config.dsfsd)

# config1 = AutoConfig.from_pretrained('bert-base-uncased', finetuning_task='sst2')
# config2 = AutoConfig.from_pretrained('bert-base-uncased', finetuning_task='stsb')

# print(config1.num_labels)
# print(config2.num_labels)

# from data.glue import load_unified_dataset
# from datasets import load_dataset
# import evaluate

# # ds = load_dataset('glue', 'stsb')
# ds = load_dataset('glue', 'sst2')
# print(ds)
# print(ds['train'].features['label'].names)

import evaluate
metric = evaluate.load('glue', 'sst2')
print(type(metric))
print(metric)
metric.add_batch(predictions=torch.tensor([1, 0, 1], dtype=torch.long), references=torch.tensor([1, 0, 1], dtype=torch.long))
print(metric.compute())
metric.add_batch(predictions=torch.tensor([0, 0, 0], dtype=torch.long), references=torch.tensor([1, 1, 1], dtype=torch.long))
print(metric.compute())
metric.add_batch(predictions=torch.tensor([1, 0, 1], dtype=torch.long), references=torch.tensor([1, 0, 1], dtype=torch.long))
metric.add_batch(predictions=torch.tensor([0, 0, 0], dtype=torch.long), references=torch.tensor([1, 1, 1], dtype=torch.long))
print(metric.compute())
print(metric.name)

# from defenses.basic_defense import randperm_with_fixed

# a = randperm_with_fixed(10, [0, 7])
# print(a)


# from transformers import AutoModel
# model = AutoModel.from_pretrained('./save/models/obfuslm-roberta-base-sst2')
# print(model.name_or_path)