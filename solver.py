import torch
from scipy.optimize import linear_sum_assignment
from lap import lapjv
import numpy as np
from sklearn.neighbors import KDTree
from eia.utils.cost import L2CostMatrix, EdnnCostMatrix, CosineCostMatrix

# [NOTE] Must use float64 for all computations below, otherwise the precision is not enough and all results 
# will be WRONG!

def ednn(original: torch.Tensor, shuffled: torch.Tensor):
    cost_mat = EdnnCostMatrix()(shuffled, original)
    match_idx = cost_mat.min(dim=1).indices
    n = original.shape[0]
    matches = list(zip(range(n), match_idx))
    return matches, 0


def hungarian(original: torch.Tensor, shuffled: torch.Tensor):
    dist_original = L2CostMatrix()(original, original).sort(axis=1).values
    dist_shuffled = L2CostMatrix()(shuffled, shuffled).sort(axis=1).values

    cost_mat = L2CostMatrix()(dist_shuffled, dist_original)
    row_idx, col_idx = linear_sum_assignment(cost_mat)
    matches = list(zip(row_idx, col_idx))
    cost = cost_mat[row_idx, col_idx].sum()

    return matches, cost

def jv_dist(original: torch.Tensor, shuffled: torch.Tensor, test=0):
    CostType = L2CostMatrix
    dist_original = CostType()(original, original).sort(axis=1).values
    dist_shuffled = CostType()(shuffled, shuffled).sort(axis=1).values

    print(dist_original[test, :50])
    print(dist_shuffled[0, :50])

    cost_mat = L2CostMatrix()(dist_shuffled, dist_original)
    cost, row_ind, col_ind = lapjv(cost_mat.cpu().numpy())
    n = original.shape[0]
    matches = list(zip(range(n), row_ind))
    return matches, cost


def kd_tree(original: torch.Tensor, shuffled: torch.Tensor):
    """
    Works indeed, but slower than jv.
    """
    dist_original = L2CostMatrix()(original, original).sort(axis=1).values
    dist_shuffled = L2CostMatrix()(shuffled, shuffled).sort(axis=1).values

    tree = KDTree(dist_shuffled)
    dist, indices = tree.query(dist_original, k=1)
    n = original.shape[0]
    matches = list(zip(range(n), indices))
    cost = dist.sum()
    return matches, cost


def sinkhorn(cost: torch.Tensor, reg=0.1, k = 3, max_iters=1000, mask=None):
    n, m = cost.shape

    mu = torch.full((n, ), 1.0 / n, device=cost.device, dtype=cost.dtype)
    nu = torch.full((m, ), 1.0 / m, device=cost.device, dtype=cost.dtype)

    K = torch.exp(-cost / reg)
    if mask is not None:
        K = K * mask.to(cost.dtype)
    
    u = torch.ones_like(mu)
    v = torch.ones_like(nu)

    for it in range(max_iters):
        u = mu / (K @ v + 1e-12)
        v = nu / (K.t() @ u + 1e-12)
    
    P = (u.unsqueeze(1) * K) * v.unsqueeze(0)
    
    matches = P.topk(k, dim=1)

    return matches.indices, matches.values


def sinkhorn_max(original: torch.Tensor, shuffled: torch.Tensor, reg=0.1, num_iters=200, device=torch.device("cpu")):
    dist_original = L2CostMatrix()(original, original).sort(axis=1).values
    dist_shuffled = L2CostMatrix()(shuffled, shuffled).sort(axis=1).values

    cost_mat = L2CostMatrix()(dist_shuffled, dist_original)
    logK = - cost_mat / reg
    n = original.shape[0]
    logu = torch.zeros(n).to(device)
    logv = torch.zeros(n).to(device)
    for i in range(num_iters):
        logu = - torch.logsumexp(logK + logv.unsqueeze(0), dim=1)
        logv = - torch.logsumexp(logK + logu.unsqueeze(1), dim=0)
    logP = logK + logu.unsqueeze(1) + logv.unsqueeze(0)

    # Option 1: use hungarian to find the final match (only a few iters are needed because P is quite converged)
    # P = torch.exp(logP)
    # row_ind, col_ind = linear_sum_assignment(-P.cpu().detach().numpy())
    # matches = list(zip(row_ind, col_ind))
    # cost = cost_mat[row_ind, col_ind].sum()
    # return matches, cost

    # Option 2: Just directly use P as the assignment probaility and greedily takes the assignment with max prob
    idx = logP.argmax(dim=1)
    row_idx = list(range(n))
    col_idx = idx.cpu().numpy().tolist()
    matches = list(zip(row_idx, col_idx))
    cost = cost_mat[row_idx, col_idx].sum()
    return matches, cost


def sinkhorn_topk(original: torch.Tensor, shuffled: torch.Tensor, k = 3, reg=0.1, num_iters=200):
    dist_original = L2CostMatrix()(original, original).sort(axis=1).values
    dist_shuffled = L2CostMatrix()(shuffled, shuffled).sort(axis=1).values

    cost_mat = L2CostMatrix()(dist_shuffled, dist_original)
    # logK = - cost_mat / reg
    # n = original.shape[0]
    # logu = torch.zeros(n).to(device)
    # logv = torch.zeros(n).to(device)
    # for i in range(num_iters):
    #     logu = - torch.logsumexp(logK + logv.unsqueeze(0), dim=1)
    #     logv = - torch.logsumexp(logK + logu.unsqueeze(1), dim=0)
    # logP = logK + logu.unsqueeze(1) + logv.unsqueeze(0)

    # matches = logP.topk(k, dim=1).indices
    matches, costs = sinkhorn(cost_mat, reg=reg, k=k, max_iters=num_iters)

    return matches, costs


def knn(original: torch.Tensor, shuffled: torch.Tensor, k=1):
     # CostType = L2CostMatrix
    CostType = CosineCostMatrix
    cost = CostType()(shuffled, original)
    closest = cost.argsort(dim = 1, descending=False)
    matches = closest[:, :k]
    return matches


def normalize(v, eps=1e-12):
    v = v - v.mean(dim=1, keepdim=True)
    v = v / (v.norm(dim=1, p=2, keepdim=True) + eps)
    return v

def knn_with_dist_invariant(original: torch.Tensor, shuffled: torch.Tensor, k = 3, device=torch.device("cpu"), test=0):
    dist_original = CosineCostMatrix()(original, original).sort(axis=1).values
    dist_shuffled = CosineCostMatrix()(shuffled, shuffled).sort(axis=1).values

    # dist_original = normalize(dist_original)
    # dist_shuffled = normalize(dist_shuffled)

    print(dist_original[test, :50])
    print(dist_shuffled[0, :50])
    print(dist_original[test, -50:])
    print(dist_shuffled[0, -50:])

    a = dist_original[test, :]
    b = dist_shuffled[0, :]
    test_dist = L2CostMatrix()(a.unsqueeze(0), b.unsqueeze(0))[0, 0]
    print('dist: ', test_dist)

    cost = L2CostMatrix()(dist_shuffled, dist_original)
    print('quantile: ', (cost[0, :] < test_dist).sum() / len(cost[0, :]))
    # avoid "out of memory" error
    del dist_original
    del dist_shuffled
    closest = cost.argsort(dim = 1, descending=False)
    matches = closest[:, :k].cpu().numpy().tolist()

    return matches


def jv(original: torch.Tensor, shuffled: torch.Tensor):
    cost_mat = CosineCostMatrix()(shuffled, original)
    cost, row_ind, col_ind = lapjv(cost_mat.cpu().numpy())
    matches = np.expanded_dims(row_ind, axis=1)
    return matches
