import math
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, BertForMaskedLM, BertTokenizerFast

from data.glue import load_unified_dataset, sample_sentences
from eia.attacks.omnisolver.text_nll import nll_batch, nll_single
from eia.src.eia.omni_solver import ObfuscatedTokenizer, OmniMatcher
import numpy as np
from obfuslm import embed_cluster, weight_synth, obfuscate
from eia.utils.cost import CosineCostMatrix
from eia.utils.perf import progress


batch_sent = [
    "hide new secretions from the parental units ",
    "Paris is the capital of France.",
    "The quick brown fox jumps over the lazy dog.",
    "Transformers are changing natural language processing.",
]

device = torch.device("cuda:5")

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
vocabulary = tokenizer.get_vocab()

model = BertForMaskedLM.from_pretrained(model_name).to(device)
token_embedding_weights = model.get_input_embeddings().weight
print(token_embedding_weights.shape)

special_token_ids = {'[CLS]': tokenizer.cls_token_id, '[SEP]': tokenizer.sep_token_id, '[MASK]': tokenizer.mask_token_id, '[PAD]': tokenizer.pad_token_id}
obfus_tokenizer = ObfuscatedTokenizer(tokenizer, special_token_ids=special_token_ids)

shuffled_token_embedding_weights = token_embedding_weights[obfus_tokenizer.mapping]

k = 5
beta = 0.99
epsilon = 1.0
# X = torch.as_tensor(shuffled_token_embedding_weights, dtype=torch.float64).to(device)
# M = embed_cluster(X, k, beta)
# W = weight_synth(X, M, epsilon)
# Y = torch.mm(W, X)
Y = obfuscate(
    torch.as_tensor(shuffled_token_embedding_weights, dtype=torch.float64).to(device),
    k=k, epsilon=epsilon, beta=beta)
Y_ = torch.as_tensor(token_embedding_weights, dtype=torch.float64).to(device)

original = Y_
shuffled = Y
omni = OmniMatcher(model, original, shuffled, prior_weight=0.1, special_token_ids=special_token_ids, match_method="sinkhorn", device=device)
# omni = OmniMatcher(model, original, shuffled, special_token_ids=special_token_ids, match_method="max", device=device)

batch = obfus_tokenizer(batch_sent)
# Before queries
# omni.match()
print("Prior top1: ", omni.prior_topk_matched(obfus_tokenizer.mapping, k=1))
print("Prior top5: ", omni.prior_topk_matched(obfus_tokenizer.mapping, k=5))
print("Prior top20: ", omni.prior_topk_matched(obfus_tokenizer.mapping, k=20))
print("Prior top100: ", omni.prior_topk_matched(obfus_tokenizer.mapping, k=100))
# After queries
omni.step(batch)
omni.match()
print("Post recovered number: ", np.sum(obfus_tokenizer.mapping == omni.assignment.cpu().numpy()))

omni.debug(tokenizer, omni.debug_shuffled_ids, obfus_tokenizer.mapping[omni.debug_shuffled_ids.cpu().numpy()])


TASK = "qnli"
# TASK = "sst2"
raw_datasets = load_unified_dataset(TASK)

batch_size = 16
n_epochs = 10

for j in range(n_epochs):
    handle = progress(total=len(raw_datasets))
    for i in range(0, len(raw_datasets), batch_size):
        # if i % 10 == 0:
        #     omni.match()
        batch = raw_datasets[i:(i+batch_size)]['text']
        batch = obfus_tokenizer(batch)
        omni.step(batch)
        progress(handle=handle, steps=batch_size)
    print("[Epoch %d] NLL cost: %0.3f, Post recovered number: %d" % (j, omni.global_nll_cost(), np.sum(obfus_tokenizer.mapping == omni.assignment.cpu().numpy())))
    progress(handle=handle)

debug_ids = omni.debug_shuffled_ids[:20]
omni.debug(tokenizer, debug_ids, obfus_tokenizer.mapping[debug_ids.cpu().numpy()])