import torch
from transformers import PretrainedConfig, get_scheduler, PreTrainedTokenizer
from dataclasses import dataclass
from tqdm import tqdm
import numpy as np
import copy
from datasets import Dataset
from functools import lru_cache
# from cachetools import LFUCache, cached
# from sklearn.metrics.pairwise import euclidean_distances
from scipy.spatial.distance import cdist
from scipy.special import softmax
import time


from ..basic_defense import Defense, BasicDefenseConfig
from ...utils import extended_special_tokens
from ...data.preprocess import count_token_frequency, DatasetProcessor
from ...utils.cost import L2CostMatrix

@torch.no_grad
def cal_probability(word_embed_1, word_embed_2, epsilon):
    distance = L2CostMatrix()(word_embed_1, word_embed_2)
    sim_matrix = -distance
    prob_matrix = torch.softmax(epsilon * sim_matrix / 2, axis=1)
    return prob_matrix

# lfu = LFUCache(maxsize=2048)

class SamplingProbs:
    def __init__(self, all_embs, sensitive_embs, epsilon):
        # self.all_embs = all_embs
        # self.sensitive_embs = sensitive_embs
        self.all_embs = all_embs.cpu().numpy()
        self.sensitive_embs = sensitive_embs.cpu().numpy()
        self.epsilon = epsilon
    
    @lru_cache(8192)
    # @cached(cache=lfu)
    @torch.no_grad
    def __getitem__(self, i):
        # distance = L2CostMatrix()(self.all_embs[i:i+1], self.sensitive_embs)[0]
        # sim_vector = -distance
        # probs = torch.softmax(self.epsilon * sim_vector / 2, dim=-1).cpu()
        # return probs

        distance = cdist(self.all_embs[i:i+1], self.sensitive_embs)[0]
        sim_vector = -distance
        probs = softmax(self.epsilon * sim_vector / 2, axis=0)
        return probs
    
    def get_probs(self, ids):
        # distance = L2CostMatrix()(self.all_embs[ids], self.sensitive_embs)
        # sim_vector = -distance
        # probs = torch.softmax(self.epsilon * sim_vector / 2, dim=-1).cpu()
        # return probs
        probs = torch.concat([self.__getitem__(id).unsqueeze(0) for id in ids], dim=0)
        return probs
    
    def __getstate__(self):
        """
        For stable fingerprint of dataset mapping.
        """
        return {
            'all_embs': self.all_embs,
            'sensitive_embs': self.sensitive_embs,
            'epsilon': self.epsilon
        }

# @torch.no_grad
# @lru_cache(8096)
# def sampling_probs(i, all_embs, sensitive_embs, epsilon):
#     distance = L2CostMatrix()(all_embs[i:i+1], sensitive_embs)[0]
#     sim_vector = -distance
#     probs = torch.softmax(epsilon * sim_vector / 2, axis=1)
#     return probs

class SanitizerInfo:
    """
    Wrap all necessary sanitization information in this class and implement `__getstate__` to generate
    stable fingerprint for `dataset.map`.
    """
    def __init__(self):
        self.sensitive = None
        self.sensitive_set = None
        self.filter_set = None
        self.prob_matrix = None
        self.coin_threshold = None
        # Use a different seed to prevent the same dataset sanitization (through `map`) for different instances
        self.seed = None

    def set_sensitive(self, sensitive):
        self.sensitive = sensitive
        self.sensitive_set = set(self.sensitive)

    def __getstate__(self):
        """
        For stable fingerprint of dataset mapping.
        """
        return {
            'sensitive': self.sensitive,
            'filter_set': self.filter_set,
            'prob_matrix': self.prob_matrix,
            'coin_threshold': self.coin_threshold,
            'seed': self.seed
        }
    
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.sensitive_set = set(self.sensitive)


# def sanitize(sample, sensitive, sensitive_set, filter_set, prob_matrix, coin_threshold):
def sanitize(sample, sample_idx, sanitizer_info: SanitizerInfo):
    """
    Sanitize the sample. This has to be a top-level module function in order to guarantee a stable 
    fingerprint for dataset mapping.
    """
    sanitized_sample = copy.deepcopy(sample)
    sanitized_sample['original_input_ids'] = copy.deepcopy(sanitized_sample['input_ids'])
    ids = sanitized_sample['input_ids']
    coins = np.random.rand(len(ids))

    for i in range(len(ids)):
        if ids[i] in sanitizer_info.filter_set:
            continue
        if ids[i] in sanitizer_info.sensitive_set or coins[i] <= sanitizer_info.coin_threshold:
            idx = np.random.choice(len(sanitizer_info.prob_matrix[ids[i]]), 1, p=sanitizer_info.prob_matrix[ids[i]])[0]
            ids[i] = sanitizer_info.sensitive[idx]

    # probs = sanitizer_info.prob_matrix.get_probs(ids)
    # idxes = torch.multinomial(probs, num_samples=1, replacement=True).squeeze(1)
    # for i in range(len(ids)):
    #     if ids[i] in sanitizer_info.filter_set:
    #         continue
    #     if ids[i] in sanitizer_info.sensitive_set or coins[i] <= sanitizer_info.coin_threshold:
    #         ids[i] = sanitizer_info.sensitive[idxes[i]]
    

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

# def build_sanitization_matrix(model, sensitive, epsilon):
#     embs = model.get_input_embeddings().weight.data.cpu().double()
#     sensitive_embs = embs[sensitive]
#     prob_matrix = cal_probability(embs, sensitive_embs, epsilon=epsilon)
#     prob_matrix = prob_matrix.numpy().astype(np.float64)
#     # prob_matrix = prob_matrix / prob_matrix.sum(axis=1, keepdims=True)

#     return prob_matrix

def build_sanitization_matrix(model, sensitive, epsilon):
    # embs = model.get_input_embeddings().weight.data.cpu().double()
    embs = model.get_input_embeddings().weight.data.double()
    sensitive_embs = embs[sensitive]
    prob_matrix = SamplingProbs(embs, sensitive_embs, epsilon)
    # prob_matrix = cal_probability(embs, sensitive_embs, epsilon=epsilon)
    # prob_matrix = prob_matrix.numpy().astype(np.float64)
    # prob_matrix = prob_matrix / prob_matrix.sum(axis=1, keepdims=True)

    return prob_matrix

@dataclass
class SantextConfig(BasicDefenseConfig):
    sensitive_percentage: float = 0.9
    epsilon: float = 3
    nonsensitive_sanitized_prob: float = 0.3
    seed: int = 0


class Santext(Defense):
    def __init__(self, config: SantextConfig=None):
        super().__init__('santext')
        self.config = config
        # self.sensitive = self.prob_matrix = None
        self.sanitizer_info = SanitizerInfo()
    
    def configure(self, datasets):
        if self.sanitizer_info.sensitive is None:
            self.sanitizer_info.set_sensitive(build_sensitive_tokens(datasets['train'], self.native_tokenizer, self.config.sensitive_percentage))
            self.sanitizer_info.prob_matrix = build_sanitization_matrix(self.model, self.sanitizer_info.sensitive, self.config.epsilon)

        return super().configure(datasets)
    
    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        np.random.seed(int(time.time()) % (2**32 - 1))
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.native_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .apply(
                    sanitize,
                    fn_kwargs={'sanitizer_info': self.sanitizer_info},
                    num_proc=16,
                    load_from_cache_file=False,
                    with_indices=True,
                    desc="Sanitizing") \
                .finalize_dataloader(self.native_tokenizer, batch_size=batch_size, shuffle=kwargs.get('shuffle', True))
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
        self.manager.save_json(list(self.sanitizer_info.sensitive), 'sensitive.json', branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        """
        if self.config is None:
            self.config = SantextConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora)
        if model_name is None:
            self.sanitizer_info.set_sensitive(self.manager.load_json('sensitive.json', branch=branch))
            self.sanitizer_info.prob_matrix = build_sanitization_matrix(self.model, self.sanitizer_info.sensitive, self.config.epsilon)
        self.sanitizer_info.filter_set = set(self.filter_tokens)
        self.sanitizer_info.coin_threshold = self.config.nonsensitive_sanitized_prob
        self.sanitizer_info.seed = self.config.seed
        
        return self
    
    @property
    def tokenizer(self):
        return self.native_tokenizer
