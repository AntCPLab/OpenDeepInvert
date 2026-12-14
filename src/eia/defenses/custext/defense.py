import torch
from transformers import PretrainedConfig, get_scheduler, PreTrainedTokenizer
from dataclasses import dataclass
from tqdm import tqdm
import numpy as np
import copy
from datasets import Dataset
from functools import lru_cache
import math
import time

from ..basic_defense import Defense, BasicDefenseConfig
from ...utils import extended_special_tokens
from ...data.preprocess import count_token_frequency, DatasetProcessor
from ...utils.cost import L2CostMatrix
from ...utils.perf import time_log, processing_log
from ...utils.manager import get_manager
from ...utils.cost import CosineCostMatrix


def clustering(X, k):
    """
    This is similar to the procedure used in ObfuLM.
    """
    X = X.float()   # The `quantile` function used later only supports float32 or double, but not float16 or lower
    n = X.shape[0]
    chunk_size = 128
    clusters = []
    token2cluster = {}
    assigned = torch.zeros(n, dtype=torch.bool, device=X.device)
    pro_bar = tqdm(range(math.ceil(n / chunk_size)))
    pro_bar.set_description("Clustering")
    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n)
        chunk = X[chunk_start:chunk_end, :]
        D = 1 - CosineCostMatrix()(chunk, X)

        # Sort each row in descending order
        I = torch.argsort(D, dim=1, descending=True)
        
        for i in range(chunk_start, chunk_end):
            if assigned[i]:
                continue
            # Current row's candidate points in descending order
            row_idx = I[i-chunk_start]
            # Select points that are not assgiend
            mask = ~assigned[row_idx]
            # Take out the top k points
            sel = row_idx[mask][:k]

            assigned[sel] = True
            clusters.append(sel.tolist())
            token2cluster.update([(x.item(), len(clusters)-1) for x in sel])
        pro_bar.update(1)
    return clusters, token2cluster


class Sanitizer:
    """
    Wrap all necessary sanitization information in this class and implement `__getstate__` to generate
    stable fingerprint for `dataset.map`.
    """
    def __init__(self, model, epsilon, k):
        self.embs = model.get_input_embeddings().weight.data.double()
        self.clusters, self.token2cluster = clustering(self.embs, k)

        self.epsilon = epsilon
        self.k = k
        self.prob_matrices = []
        self.id2idx = np.zeros(self.embs.shape[0], dtype=int)
        for cluster in self.clusters:
            cluster_embs = self.embs[cluster]
            sim = 1 - CosineCostMatrix()(cluster_embs, cluster_embs)
            sim_min = sim.min()
            sim_max = sim.max()
            u = (sim - sim_min) / (sim_max - sim_min)
            prob = torch.softmax(u * epsilon / 2, dim=-1)
            self.prob_matrices.append(prob.cpu().numpy())
            
            for i in range(len(cluster)):
                self.id2idx[cluster[i]] = i

        self.embs = self.embs.cpu().numpy()

        self.sensitive = None
        self.sensitive_set = None
        self.filter_set = None
        # Use a different seed to prevent the same dataset sanitization (through `map`) for different instances
        self.seed = None

    def set_sensitive(self, sensitive):
        self.sensitive = sensitive
        self.sensitive_set = set(self.sensitive)
    
    def sample(self, id):
        cluster_id = self.token2cluster[id]
        probs = self.prob_matrices[cluster_id][self.id2idx[id]]
        idx = np.random.choice(len(probs), 1, p=probs)[0]
        return self.clusters[cluster_id][idx]
    
    def __getstate__(self):
        """
        For stable fingerprint of dataset mapping.
        """
        # return {
        #     'embs': self.embs,
        #     'clusters': self.clusters,
        #     'token2cluster': self.token2cluster,
        #     'epsilon': self.epsilon,
        #     'k': self.k,
        #     'sensitive': self.sensitive,
        #     'filter_set': self.filter_set,
        #     'seed': self.seed,
        # }
        return self.__dict__.copy()
    
    def __setstate__(self, state):
        self.__dict__.update(state)


def sanitize(sample, sample_idx, sanitizer: Sanitizer):
    """
    Sanitize the sample. This has to be a top-level module function in order to guarantee a stable 
    fingerprint for dataset mapping.
    """
    sanitized_sample = copy.deepcopy(sample)
    sanitized_sample['original_input_ids'] = copy.deepcopy(sanitized_sample['input_ids'])
    ids = sanitized_sample['input_ids']
    for i in range(len(ids)):
        if ids[i] in sanitizer.filter_set:
            continue
        if ids[i] in sanitizer.sensitive_set:
            ids[i] = sanitizer.sample(ids[i])

    return sanitized_sample

def build_sensitive_tokens(dataset: Dataset, tokenizer: PreTrainedTokenizer, sensitive_percentage):
    vocab_freq = count_token_frequency(dataset, tokenizer)

    sensitive_count = int(sensitive_percentage * len(vocab_freq))
    words = [key for key, _ in vocab_freq.most_common()]
    sensitive = words[-sensitive_count - 1:]

    sensitive = tokenizer.convert_tokens_to_ids(sensitive)
    filter_tokens = set(extended_special_tokens(tokenizer))
    sensitive = sorted(list(set(sensitive) - filter_tokens))

    return sensitive


@dataclass
class CustextConfig(BasicDefenseConfig):
    sensitive_percentage: float = 0.9
    epsilon: float = 3
    k: int = 20
    seed: int = 0


class Custext(Defense):
    def __init__(self, config: CustextConfig=None):
        super().__init__('custext')
        self.config = config
        self.sanitizer = None
    
    def configure(self, datasets):
        if self.sanitizer.sensitive is None:
            self.sanitizer.set_sensitive(build_sensitive_tokens(datasets['train'], self.native_tokenizer, self.config.sensitive_percentage))

        return super().configure(datasets)
    
    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        np.random.seed(int(time.time()) % (2**32 - 1))
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.native_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .apply(
                    sanitize,
                    fn_kwargs={'sanitizer': self.sanitizer},
                    num_proc=16,
                    load_from_cache_file=False,
                    with_indices=True,
                    desc="Sanitizing") \
                .finalize_dataloader(self.native_tokenizer, batch_size=batch_size)
        return dataloader
                
    @torch.no_grad
    def eval(self, epoch_id=0):
        return super().eval(self.eval_dataloader, epoch_id=epoch_id)
    
    def save(self, branch=None):
        """
        Save model, tokenizer, and sensitive tokens to a preconfigured directory in the global project manager.
        """
        # Also save tokenizer so that it is convenient to use AutoTokenizer to load from the path
        self.manager.save_model(self.model, tokenizer=self.native_tokenizer, branch=branch)
        self.manager.save_json(list(self.sanitizer.sensitive), 'sensitive.json', branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        """
        if self.config is None:
            self.config = CustextConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora)

        self.sanitizer = Sanitizer(self.model, self.config.epsilon, self.config.k)
        if model_name is None:
            self.sanitizer.set_sensitive(self.manager.load_json('sensitive.json', branch=branch))
        self.sanitizer.filter_set = set(self.filter_tokens)
        self.sanitizer.seed = self.config.seed
        
        return self
    
    @property
    def tokenizer(self):
        return self.native_tokenizer
