import torch
from torch.distributions.laplace import Laplace
from dataclasses import dataclass
import math
from tqdm import tqdm
from accelerate.logging import get_logger

from ...utils.cost import CosineCostMatrix
from ..basic_defense import Defense, BasicDefenseConfig
from ...utils.manager import get_manager
from ..basic_defense import randperm_with_fixed
from ...utils.shuffled_tokenizer import ShuffledTokenizer
from ...data.preprocess import DatasetProcessor

logger = get_logger(__name__)

def embed_cluster(X, k, beta):
    X = X.float()   # The `quantile` function used later only supports float32 or double, but not float16 or lower
    n = X.shape[0]
    chunk_size = 128
    clusters = []
    token2cluster = {}
    assigned = torch.zeros(n, dtype=torch.bool, device=X.device)
    pro_bar = tqdm(range(math.ceil(n / chunk_size)), disable=not get_manager().is_main_process)
    pro_bar.set_description("Embedding cluster")
    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n)
        chunk = X[chunk_start:chunk_end, :]
        D = 1 - CosineCostMatrix()(chunk, X)

        # Each row's quantile point
        gamma = torch.quantile(D, beta, dim=1, keepdim=True)
        # Sort each row in descending order
        I = torch.argsort(D, dim=1, descending=True)
        
        for i in range(chunk_start, chunk_end):
            if assigned[i]:
                continue
            # Current row's candidate points in descending order
            row_idx = I[i-chunk_start]
            # Select points that are: 1. not assgiend; 2. with similarity > gamma[i]
            mask = (~assigned[row_idx]) & (D[i-chunk_start, row_idx] >= gamma[i-chunk_start])
            # Take out the top k points
            sel = row_idx[mask][:k]

            assigned[sel] = True
            clusters.append(sel.tolist())
            token2cluster.update([(x, len(clusters)-1) for x in sel])
        pro_bar.update(1)
    return clusters, token2cluster


def weight_synth(X, M, epsilon):
    m = X.shape[0]
    W = []

    pro_bar = tqdm(range(len(M)), disable=not get_manager().is_main_process)
    pro_bar.set_description("Computing cluster weight matrices")
    for l in range(len(M)):
        S = M[l]
        Y = X[S, :]

        sigma = 1 - CosineCostMatrix()(Y, Y)
        if epsilon is not None:
            e = sigma * epsilon / 2
            u = torch.log(e) - torch.logsumexp(e, dim=1, keepdim=True)
            delta_u = u.max(dim=1, keepdim=True).values - u.min(dim=1, keepdim=True).values

            # [TODO] need to find out whether they sample a scalar nosie or a vector noise
            u_prime = u + Laplace(0, delta_u.repeat(1, u.shape[1])/epsilon + 1e-8).sample()
            u_tilde = torch.softmax(u_prime, dim=1)
        else:
            # u_tilde = torch.log(sigma) - torch.logsumexp(sigma, dim=1, keepdim=True)
            u_tilde = torch.softmax(sigma, dim=1)

        W.append(u_tilde)

        pro_bar.update(1)

    return W


def obfuscate(X, k = 5, epsilon = 1.0, beta = 0.99):
    M = embed_cluster(X, k, beta)
    W = weight_synth(X, M, epsilon)
    Y = torch.mm(W, X)
    return Y


@dataclass
class ObfusLMConfig(BasicDefenseConfig):
    k: int = 10
    epsilon: float = 0.1
    beta: float = 0.99
    require_obfuscate: bool = True


class ObfusLM(Defense):
    def __init__(self, config: ObfusLMConfig=None):
        super().__init__('obfuslm')
        self.config = config

    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.shuffled_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .finalize_dataloader(self.shuffled_tokenizer, batch_size=batch_size, shuffle=kwargs.get('shuffle', True))
        return dataloader

    @torch.no_grad
    def _embed_cluster(self, X):
        return embed_cluster(X, self.config.k, self.config.beta)

    @torch.no_grad
    def _weight_synth(self, X, M):
        return weight_synth(X, M, self.config.epsilon)

    @torch.no_grad
    def obfuscate(self):
        # Only the *input* embedding is obfuscated here; what that implies for
        # the LM head depends on `config.tie_word_embeddings`:
        #
        #   tied   -- `lm_head.weight` is the same Parameter as the input
        #             embedding, so rebinding `.data` in `hook_model` moves both.
        #             Logits are then produced in the obfuscated vocabulary
        #             space, which is exactly what `shuffled_tokenizer.decode`
        #             expects. Nothing to do.
        #   untied -- the head keeps its original rows, so logits come out in the
        #             *original* vocabulary space while the ids decoded by
        #             `update_task_metric` are shuffled, i.e. predicted text is
        #             garbage for generation tasks. Two ways out:
        #   (a) obfuscate the head rows too, with the same per-cluster linear
        #       mixing computed below (not merely a permutation), or
        #   (b) decode `pred_tokens` with `org_tokenizer` instead of
        #       `shuffled_tokenizer` (see the `tokenizer` property).
        #
        # None of the generation models in `model_lookup` is tied (llama3-8b,
        # llama3.2-3b, mistral, qwen2.5-7b, qwen3.5-27b all set
        # `tie_word_embeddings=False`), so the untied branch is the one that
        # matters here -- and neither (a) nor (b) is applied today.
        org_emb = self.model.get_input_embeddings().weight
        shuffled_emb = org_emb[self.permutation]
        self.clusters, self.token2cluster = self._embed_cluster(shuffled_emb)
        self.cluster_weight_matrices = self._weight_synth(shuffled_emb, self.clusters)
        self.obfuscated_word_embeddings = torch.zeros_like(shuffled_emb)

        pro_bar = tqdm(range(len(self.clusters)), disable=not self.manager.is_main_process)
        pro_bar.set_description("Obfuscating word embeddings")
        for i in range(len(self.clusters)):
            cluster_emb = shuffled_emb[self.clusters[i], :]
            cluster_emb = torch.mm(self.cluster_weight_matrices[i], cluster_emb)
            self.obfuscated_word_embeddings[self.clusters[i], :] = cluster_emb
            pro_bar.update(1)
        
    def hook_model(self):
        if self.config.require_obfuscate:
            self.obfuscate()
            self.orig_word_emb = self.model.get_input_embeddings().weight.data.detach().clone()
            self.config.require_obfuscate = False
        self.model.get_input_embeddings().weight.data = self.obfuscated_word_embeddings.type_as(self.model.get_input_embeddings().weight.data)
        return self
    
    def unhook_model(self):
        if hasattr(self, 'orig_word_emb'):
            self.model.base_model.embeddings.word_embeddings.weight.data = self.orig_word_emb
        return self
                
    @torch.no_grad
    def eval(self, epoch_id=0):
        return super().eval(self.eval_dataloader, epoch_id=epoch_id)
    
    def save(self, branch=None):
        """
        Save model, tokenizer, and permutation to a preconfigured directory in the global project manager.
        """
        # Also save tokenizer so that it is convenient to use AutoTokenizer to load from the path
        self.manager.save_model(self.model, tokenizer=self.shuffled_tokenizer.org_tokenizer, branch=branch)
        self.manager.save_tensor(self.permutation, 'permutation.pt', branch=branch)
        # Manually saving the obfuscated embedding is necessary because we might use LoRA to train the model, in which case only the LoRA adapter is saved in `save_model`.
        self.manager.save_tensor(self.obfuscated_word_embeddings, 'obf_word_embs.pt', branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None, attn_implementation=None):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        """
        if model_name is None:
            self.config = ObfusLMConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora, attn_implementation=attn_implementation)
        if model_name is not None:
            self.permutation = randperm_with_fixed(len(self._native_tokenizer), # NOTE: self._native_tokenizer.vocab_size is not always equal to the full size ()
                                                   self.filter_tokens, 
                                                   device=self.manager.device)
        else:
            self.permutation = self.manager.load_tensor('permutation.pt', branch=branch)
            try:
                self.obfuscated_word_embeddings = self.manager.load_tensor('obf_word_embs.pt', branch=branch)
            except FileNotFoundError as e:
                logger.warning(e)
                logger.warning("Falling back to use the saved model's embeddings. This might be unexpected. Use the result in caution.")
                self.obfuscated_word_embeddings = self.model.get_input_embeddings().weight.data


        self.permutation_rev = torch.argsort(self.permutation)
        
        self.shuffled_tokenizer = ShuffledTokenizer(self._native_tokenizer, self.permutation.cpu().numpy())
        return self
    
    @property
    def tokenizer(self):
        return self.shuffled_tokenizer
    
    @torch.no_grad
    def shuffled_to_original(self, shuffled_ids):
        return self.permutation[shuffled_ids]
    
    @torch.no_grad
    def original_to_shuffled(self, ids):
        return self.permutation_rev[ids]