from ...utils.cost import CosineCostMatrix
import numpy as np
import torch
from text_nll import compute_nll
from ...utils import expand_to_dense
from ...utils.metrics import topk_matched
from solver import sinkhorn
from perf import time_log

class ObfuscatedTokenizer:
    def __init__(self, tokenizer, special_token_ids: dict = {}):
        """
        
        :param special_token_ids: 
        """
        self.tokenizer = tokenizer
        # An array whose i-th entry denotes the original 
        # token ID that is mapped to the i-th shuffled token.
        self.mapping = np.random.permutation(len(tokenizer.get_vocab()))
        # The reverse mapping whose i-th entry denotes the shuffled token ID that is mapped to
        # the i-th original token.
        self.rev_mapping = np.argsort(self.mapping)

        if len(special_token_ids) > 0:
            for id in special_token_ids.values():
                prev = self.mapping[id]
                self.mapping[id] = id
                self.mapping[self.rev_mapping[id]] = prev
            self.rev_mapping = np.argsort(self.mapping)        

    def __call__(self, batch):
        """
        :param batch: a list of text sequences

        :return shuffled_input_ids: the shuffled ids for tokenized input, 
            matrix of shape [B, L], where B is the batch size, L is the padded / truncated uniform length
        :return mask: the mask for tokenized input (0 for a padded token, 1 for a valid token),
            matrix of shape [B, L], where B is the batch size, L is the padded / truncated uniform length
        """
        enc = self.tokenizer(
            batch,
            padding=True,
            truncation=True
        )
        # print(enc)
        input_ids = enc['input_ids'] # [B, L]
        attention_mask = enc['attention_mask']   #[B, L]
        shuffled_input_ids = np.array([self.rev_mapping[row] for row in input_ids])
        # print(shuffled_input_ids)
        return shuffled_input_ids, attention_mask


class OmniMatcher:
    def __init__(self, model, original, shuffled, prior_weight=1.0, candidate_size = 20, special_token_ids = {}, update_every=100, match_method="max", device="cpu"):
        self.model = model
        self.original = original
        self.shuffled = shuffled
        self.n = original.shape[0]
        self.prior_weight = prior_weight
        self.candidate_size = candidate_size
        self.special_token_ids = special_token_ids
        self.update_every = update_every
        self.match_method = match_method
        self.device = device
        self.assignment = []
        self.debug_shuffled_ids = torch.as_tensor([], dtype=torch.int32, device=device)
        self.initilize()

    def initilize(self):
        prior_cost = CosineCostMatrix()(self.shuffled, self.original)
        sorted_prior_cost = prior_cost.sort(dim = 1, descending=False)
        self.prior_cost = sorted_prior_cost.values[:, :self.candidate_size]
        self.candidates = sorted_prior_cost.indices[:, :self.candidate_size]
        self.candidate_nll_cost = torch.zeros_like(self.candidates, dtype=torch.float64) # [n, candidate_size]
        self.cnt = torch.zeros(self.n, dtype=torch.int32, device=self.device)   # [n]
        self.M2 = torch.zeros_like(self.candidate_nll_cost) # [n, candidate_size], M2 variance calculated with Welford
        self.current_step = 0

    def prior_topk(self, k=5):
        # only_candidates = True
        cost = self.normalized_prior_cost()
        closest = cost.sort(dim=1, descending=False)
        # if only_candidates:
        indices = self.candidates[torch.arange(self.n), closest.indices[:, :k].T].T
        return closest.values[:, :k], indices
    
    def post_topk(self, k=5):
        # only_candidates = True
        cost = self.total_cost()
        closest = cost.sort(dim=1, descending=False)
        # if only_candidates:
        indices = self.candidates[torch.arange(self.n), closest.indices[:, :k].T].T
        return closest.values[:, :k], indices

    def nll_topk(self, k=5):
        # only_candidates = True
        cost = self.normalized_nll_cost()
        closest = cost.sort(dim=1, descending=False)
        # if only_candidates:
        indices = self.candidates[torch.arange(self.n), closest.indices[:, :k].T].T
        return closest.values[:, :k], indices
    
    def prior_topk_matched(self, mapping, k=5):
        _, topk = self.prior_topk(k=k)
        matched = 0
        for i in range(len(mapping)):
            matched += int(mapping[i] in topk[i])
        return matched
    
    def global_nll_cost(self):
        """
        Given the current best assignment, compute the sum of NLL costs for all tokens.
        """
        cost = self.candidate_nll_cost.min(dim=1).values.sum()
        return cost

    def match(self):
        cost = self.total_cost()
        if self.match_method == "max":
            selection = cost.argmin(dim=1)
            selection = self.candidates[torch.arange(self.n), selection]
            
        elif self.match_method == "sinkhorn":
            cost = (cost - cost.mean(1, keepdim=True)) / (cost.std(1, keepdim=True) + 1e-9)
            expanded_cost = expand_to_dense(cost, self.candidates)
            mask = expand_to_dense(torch.ones_like(self.candidates), self.candidates)
            selection, _ = sinkhorn(expanded_cost, k=1, mask=mask, max_iters=500)
            selection = selection.squeeze(-1)
        
        self.assignment = selection
    
    def decode(self, shuffled_ids):
        """
        Decode the shuffled ids with the current best assignment.

        :param shuffled_ids: A matrix of shape [B, L], 
            where B is batch size, L is length of each sample
        :return original_ids: A matrix with the same input shape [B, L]
        """
        org_ids = self.assignment[shuffled_ids]
        return org_ids
    
    @torch.no_grad
    def step(self, batch):
        """
        :param batch: A tuple of matrices (ids, masks), where each matrix has shape [B, L], 
            where B is batch size, L is length of each sample
        """
        if self.current_step % self.update_every == 0:
            self.match()
        self.current_step += 1
        shuffled_ids, masks = batch
        shuffled_ids = torch.as_tensor(shuffled_ids, dtype=torch.int32, device=self.device)
        masks = torch.as_tensor(masks, dtype=torch.int32, device=self.device)

        self.debug_shuffled_ids = torch.cat([self.debug_shuffled_ids, (shuffled_ids * masks).flatten().unique()], dim=0).unique()

        org_ids = self.decode(shuffled_ids)
        sent_ids, token_pos, nlls = compute_nll(
            self.model, org_ids, masks, self.special_token_ids,
            shuffled_ids=shuffled_ids, candidates=self.candidates, device=self.device)
        # sent_ids: [N], token_pos: [N], nlls: [N, candidate_size]
        
        org_ids_with_nll = org_ids[sent_ids, token_pos]
        shuffled_ids_with_nll = shuffled_ids[sent_ids, token_pos]   # [N]

        # nll_cost.index_put_((org_ids_with_nll, shuffled_ids_with_nll), nlls, accumulate=True)
        batch_candidate_nll_cost = torch.zeros_like(self.candidate_nll_cost)
        batch_candidate_nll_cost.index_add_(0, shuffled_ids_with_nll, nlls)

        batch_cnt = torch.zeros_like(self.cnt)  # [n]
        batch_cnt.index_add_(0, shuffled_ids_with_nll, torch.ones_like(shuffled_ids_with_nll))

        # v = (n1 * v + n2 * v') / (n1 + n2) = v + (v' - v) * n2 / (n1 + n2)
        self.cnt += batch_cnt
        batch_mean = batch_candidate_nll_cost / (batch_cnt.unsqueeze(1) + 1e-9) # [n, candidate_size]
        delta = batch_mean - self.candidate_nll_cost # [n, candidate_size]
        self.candidate_nll_cost += delta * (batch_cnt / (self.cnt + 1e-9)).unsqueeze(1)
        # M2 <-- M2 + (new_cnt - old_cnt) * (batch_mean - old_mean) * (batch_mean - new_mean)
        self.M2 += batch_cnt.unsqueeze(1) * delta * (batch_mean - self.candidate_nll_cost)

    @torch.no_grad
    def normalized_prior_cost(self):
        # if only_candidates:
        #     prior_cost = self.prior_cost[torch.arange(self.n), self.candidates.T].T # [n, candidate_size]

        # Normalize
        prior_cost = (self.prior_cost - self.prior_cost.mean(1, keepdim=True)) / (self.prior_cost.std(1, keepdim=True) + 1e-9)
        return prior_cost
    
    @torch.no_grad
    def normalized_nll_cost(self):
        # Normalize
        nll_cost = (self.candidate_nll_cost - self.candidate_nll_cost.mean(1, keepdim=True)) / (self.candidate_nll_cost.std(1, keepdim=True) + 1e-9)

        # if not only_candidates:
        #     expanded_nll_cost = torch.zeros_like(self.prior_cost)
        #     expanded_nll_cost[torch.arange(self.n), self.candidates.T] = nll_cost.T
        #     nll_cost = expanded_nll_cost
        return nll_cost
    
    @torch.no_grad
    def row_confidence(self):
        row_var = torch.sqrt((self.M2 / self.cnt.unsqueeze(1).clamp(min=1)).mean(dim=1))    # [n]
        conf = torch.sqrt(self.cnt) / (1.0 + row_var)   # [n]
        return conf

    @torch.no_grad
    def total_cost(self):
        """
        :param only_candidates: if true, return a tensor of shape [n, candidate_size], 
            otherwise return a tensor of shape [n, n]
        """
        norm_prior = self.normalized_prior_cost()
        norm_nll = self.normalized_nll_cost()

        row_conf = self.row_confidence()

        cost = self.prior_weight * norm_prior + row_conf.unsqueeze(1) * norm_nll
        return cost


    def debug(self, tokenizer, shuffled_ids, original_ids):
        vocabulary = tokenizer.get_vocab()
        rev_vocab = dict([(vocabulary[key], key) for key in vocabulary])
        
        k = 5
        prior_costs, prior_indices = (x.cpu().tolist() for x in self.prior_topk(k=k))
        nll_costs, nll_indices = (x.cpu().tolist() for x in self.nll_topk(k=k))
        post_costs, post_indices = (x.cpu().tolist() for x in self.post_topk(k=k))

        for i in range(len(original_ids)):
            print("shuf(%d) org(%d, %s): " % (shuffled_ids[i], original_ids[i], rev_vocab[original_ids[i]]))
            prior_res = [str.format("({}, {:.3f}, {})", prior_indices[shuffled_ids[i]][j], prior_costs[shuffled_ids[i]][j], rev_vocab[prior_indices[shuffled_ids[i]][j]]) for j in range(k)]
            nll_res = [str.format("({}, {:.3f}, {})", nll_indices[shuffled_ids[i]][j], nll_costs[shuffled_ids[i]][j], rev_vocab[nll_indices[shuffled_ids[i]][j]]) for j in range(k)]
            post_res = [str.format("({}, {:.3f}, {})", post_indices[shuffled_ids[i]][j], post_costs[shuffled_ids[i]][j], rev_vocab[post_indices[shuffled_ids[i]][j]]) for j in range(k)]
            print("\t prior([%s])" % (",".join(prior_res)))
            print("\t nll([%s])" % (",".join(nll_res)))
            print("\t post([%s])" % (",".join(post_res)))
        


