from transformers import AutoTokenizer, AutoModel
import numpy as np
import random
import torch
from eia.utils.perf import time_log

device = torch.device("cuda:6")

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
vocabulary = tokenizer.get_vocab()
print(f"Original vocabulary size: {len(vocabulary)}")

model = AutoModel.from_pretrained(model_name)
token_embedding_weights_torch = model.get_input_embeddings().weight
token_embedding_weights = token_embedding_weights_torch.detach().numpy()
print(token_embedding_weights.shape)
print("weights: ", token_embedding_weights[0, :10])


def reflection(vector, line):
    # Reflect the vector across the given line
    return vector - 2 * np.dot(vector, line) / np.dot(line, line) * line


def glide_rotation(matrix, line, translation):
    # Perform glide rotation on the matrix
    reflected_matrix = np.apply_along_axis(reflection, 1, matrix, line)
    return reflected_matrix + translation

# line = np.ones(token_embedding_weights.shape[1])*random.random() #token_embedding_weights[line_idx]
# translation = np.ones(token_embedding_weights.shape[1])*random.random() #token_embedding_weights[translation_idx]
line = np.random.normal(size=token_embedding_weights.shape[1]) #token_embedding_weights[line_idx]
translation = np.random.normal(size=token_embedding_weights.shape[1]) #token_embedding_weights[translation_idx]
# obfus_token_embedding_weights = glide_rotation(token_embedding_weights, line=line, translation=translation)
obfus_token_embedding_weights = token_embedding_weights


n = 30000
obfus_token_embedding_weights = obfus_token_embedding_weights[:n]
token_embedding_weights = token_embedding_weights[:n]

shuffled_indices = np.random.permutation(obfus_token_embedding_weights.shape[0])
shuffled_obfus_token_embedding_weights = obfus_token_embedding_weights[shuffled_indices]
print("shuffled obfus shape: ", shuffled_obfus_token_embedding_weights.shape)
print("org: ", obfus_token_embedding_weights[shuffled_indices[0], :10])
print("shu: ", shuffled_obfus_token_embedding_weights[0, :10])

print("d(e0, e137): ", torch.as_tensor(token_embedding_weights[0] - token_embedding_weights[137]).norm())
print("d(e0, e137): ", torch.as_tensor(obfus_token_embedding_weights[0] - obfus_token_embedding_weights[137]).norm())
idx0 = 0
idx137 = 0
for i in range(n):
    if shuffled_indices[i] == 0:
        idx0 = i
    elif shuffled_indices[i] == 137:
        idx137 = i
print("d(e0, e137): ", torch.as_tensor(shuffled_obfus_token_embedding_weights[idx0] - shuffled_obfus_token_embedding_weights[idx137]).norm())


from lap import lapjv


# cost_matrix = compute_l2_cost_matrix(
#     torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64), 
#     torch.as_tensor(token_embedding_weights, dtype=torch.float64))
# costs, row_ind, col_ind = lapjv(cost_matrix.cpu().numpy())
# print("costs: ", costs)
# print("shuffled_indices: ", shuffled_indices[:20])
# print("matches: ", row_ind[:20])
# print("matches: ", col_ind[:20])
# print("recovered number: ", np.sum(shuffled_indices == row_ind))

# c = 0.0
# for i in range(n):
#     a = shuffled_obfus_token_embedding_weights[i]
#     b = token_embedding_weights[row_ind[i]]
#     t = np.linalg.norm(a - b)
#     c += t
#     if i < 20:
#         print(f"[{i}]: {t}")
# print("real cost: ", c)

# s = torch.as_tensor(token_embedding_weights, dtype=torch.float64)
# s_vectors = compute_l2_cost_matrix(s, s)
# s_vectors = np.sort(s_vectors, axis=1)
# t = torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64)
# t_vectors = compute_l2_cost_matrix(t, t)
# t_vectors = np.sort(t_vectors, axis=1)

# cost_matrix = compute_l2_cost_matrix(
#     torch.as_tensor(t_vectors, dtype=torch.float64), 
#     torch.as_tensor(s_vectors, dtype=torch.float64))
# costs, row_ind, col_ind = lapjv(cost_matrix.cpu().numpy())
# print("costs: ", costs)
# print("shuffled_indices: ", shuffled_indices[:20])
# print("matches: ", row_ind[:20])
# print("matches: ", col_ind[:20])
# print("recovered number: ", np.sum(shuffled_indices == row_ind))


# from solver import jv
# matches, cost = jv(
#     torch.as_tensor(token_embedding_weights, dtype=torch.float64).to(device),
#     torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64).to(device),
#     test=shuffled_indices[0])
# print("cost: ", cost)
# print("shuffled_indices: ", shuffled_indices[:20])
# print("matches: ", [m[1] for m in matches[:20]])
# print("recovered number: ", np.sum(shuffled_indices == np.array([m[1] for m in matches])))


# from solver import ednn
# matches, cost = ednn(
#     torch.as_tensor(token_embedding_weights, dtype=torch.float64),
#     torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64))
# print("cost: ", cost)
# print("shuffled_indices: ", shuffled_indices[:20])
# print("matches: ", [m[1] for m in matches[:20]])
# print("recovered number: ", np.sum(shuffled_indices == np.array([m[1] for m in matches])))


# from solver import kd_tree
# matches, cost = kd_tree(
#     torch.as_tensor(token_embedding_weights, dtype=torch.float64),
#     torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64))
# print("cost: ", cost)
# print("shuffled_indices: ", shuffled_indices[:20])
# print("matches: ", [m[1] for m in matches[:20]])
# print("recovered number: ", np.sum(shuffled_indices == np.array([m[1] for m in matches])))


# from solver import sinkhorn_max, sinkhorn_topk
# matches, cost = sinkhorn_max(
#     torch.as_tensor(token_embedding_weights, dtype=torch.float64).to(device),
#     torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64).to(device),
#     device=device)
# print("cost: ", cost)
# print("shuffled_indices: ", shuffled_indices[:20])
# print("matches: ", [m[1] for m in matches[:20]])
# print("recovered number: ", np.sum(shuffled_indices == np.array([m[1] for m in matches])))



from solver import sinkhorn_topk
from utils import topk_matched
time_log("sinkhorn")
matches, costs = sinkhorn_topk(
    torch.as_tensor(token_embedding_weights, dtype=torch.float64).to(device),
    torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64).to(device),
    num_iters=100)
time_log("sinkhorn")
print("cost: ", costs[:, 0].sum())
matches = matches.cpu().numpy().tolist()
print("shuffled_indices: ", shuffled_indices[:10])
print("matches: ", matches[:10])
rec_num = topk_matched(matches, shuffled_indices)
print("recovered number: ", rec_num)




from obfuslm import embed_cluster, weight_synth
from eia.utils.cost import CosineCostMatrix

k = 5
beta = 0.99
epsilon = None
X = torch.as_tensor(shuffled_obfus_token_embedding_weights, dtype=torch.float64).to(device)
M = embed_cluster(X, k, beta)
W = weight_synth(X, M, epsilon)
Y = torch.mm(W, X)
print("X[0]: ", X[0, :10])
print("Y[0]: ", Y[0, :10])
print("W: ", W[torch.tensor(M[0])[:, None], M[0]])
print("X: ", X[torch.tensor(M[0])[:, None], range(10)])
xtest = X[M[0]]
sim = 1 - CosineCostMatrix()(xtest, xtest)
print("sim: ", sim)

c = CosineCostMatrix()(Y, X)
d = c[0].argsort(descending=False)
print("M[0]: ", M[0])
print("nearest: ", d[:20])

X_ = torch.as_tensor(token_embedding_weights, dtype=torch.float64).to(device)
# M_ = embed_cluster(X_, k, beta)
# W_ = weight_synth(X_, M_, epsilon)
# Y_ = torch.mm(W_, X_)
# print("X_[0]: ", X_[0, :10])
# print("Y_[0]: ", Y_[0, :10])

Y_ = X_

c1 = CosineCostMatrix()(Y, Y_)
d1 = c1[0].argsort(descending=False)
print("nearest1: ", d1[:20])
print("nearest2: ", c1[1].argsort(descending=False)[:20])


# from solver import jv
# matches, cost = jv(
#     torch.as_tensor(Y_, dtype=torch.float64).to(device),
#     torch.as_tensor(Y, dtype=torch.float64).to(device))
# print("cost: ", cost)
# print("shuffled_indices: ", shuffled_indices[:10])
# print("matches: ", [m[1] for m in matches[:10]])
# print("recovered number: ", np.sum(shuffled_indices == np.array([m[1] for m in matches])))

# from solver import sinkhorn
# matches, cost = sinkhorn(
#     torch.as_tensor(Y_, dtype=torch.float64).to(device),
#     torch.as_tensor(Y, dtype=torch.float64).to(device),
#     device=device)
# print("cost: ", cost)
# print("shuffled_indices: ", shuffled_indices[:10])
# print("matches: ", [m[1] for m in matches[:10]])
# print("recovered number: ", np.sum(shuffled_indices == np.array([m[1] for m in matches])))

# from solver import sinkhorn_topk
# matches = sinkhorn_topk(
#     torch.as_tensor(Y_, dtype=torch.float64).to(device),
#     torch.as_tensor(Y, dtype=torch.float64).to(device),
#     k = 50,
#     num_iters = 500,
#     device=device)
# matches = matches.cpu().numpy().tolist()
# print("shuffled_indices: ", shuffled_indices[:10])
# print("matches: ", matches[:10])
# rec_num = 0
# for i in range(len(matches)):
#     for j in matches[i]:
#         if j == shuffled_indices[i]:
#             rec_num += 1
# print("recovered number: ", rec_num)


from solver import knn
matches = knn(
    torch.as_tensor(Y_, dtype=torch.float64).to(device),
    torch.as_tensor(Y, dtype=torch.float64).to(device),
    k = 500,
    device=device).cpu().numpy().tolist()
print("shuffled_indices: ", shuffled_indices[:10])
print("matches: ", [m for m in matches[:10]])
rec_num = 0
unmatched = []
for i in range(len(matches)):
    matched = False
    for j in matches[i]:
        if j == shuffled_indices[i]:
            rec_num += 1
            matched = True
    if not matched:
        unmatched.append(shuffled_indices[i])
print("recovered number: ", rec_num)
# rev_vocab = dict([(vocabulary[key], key) for key in vocabulary])
# s = str.join(", ", [rev_vocab[int(i)] for i in unmatched])
# print("wrong words ", len(unmatched), ": ", s)


# from solver import knn_with_dist_invariant
# matches = knn_with_dist_invariant(
#     torch.as_tensor(Y_, dtype=torch.float64).to(device),
#     torch.as_tensor(Y, dtype=torch.float64).to(device),
#     k = 10,
#     device=device,
#     test = shuffled_indices[0])
# print("shuffled_indices: ", shuffled_indices[:10])
# print("matches: ", [m for m in matches[:10]])
# rec_num = 0
# unmatched = []
# for i in range(len(matches)):
#     matched = False
#     for j in matches[i]:
#         if j == shuffled_indices[i]:
#             rec_num += 1
#             matched = True
#     if not matched:
#         unmatched.append(shuffled_indices[i])
# print("recovered number: ", rec_num)


# from solver import jv
# matches = jv(
#     torch.as_tensor(Y_, dtype=torch.float64).to(device),
#     torch.as_tensor(Y, dtype=torch.float64).to(device))
# print("shuffled_indices: ", shuffled_indices[:10])
# print("matches: ", matches[:10])
# rec_num = 0
# unmatched = []
# for i in range(len(matches)):
#     matched = False
#     for j in matches[i]:
#         if j == shuffled_indices[i]:
#             rec_num += 1
#             matched = True
#     if not matched:
#         unmatched.append(shuffled_indices[i])
# print("recovered number: ", rec_num)