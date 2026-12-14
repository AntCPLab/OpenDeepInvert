import torch
from torch.distributions.laplace import Laplace
from transformers import PretrainedConfig, get_scheduler
from dataclasses import dataclass
from tqdm import tqdm
from accelerate.logging import get_logger

from ..basic_defense import Defense, BasicDefenseConfig
from ...utils.manager import get_manager
from ..basic_defense import randperm_with_fixed
from ...utils.cte import CteExtractor
from ...utils import split_weight_decay_group
from ...utils.shuffled_tokenizer import ShuffledTokenizer
from ...data.preprocess import DatasetProcessor

logger = get_logger(__name__)

# def reflection(vector, line):
#     # Reflect the vector across the given line
#     return vector - 2 * np.dot(vector, line) / np.dot(line, line) * line


# def glide_rotation(matrix, line, translation):
#     # Perform glide rotation on the matrix
#     reflected_matrix = np.apply_along_axis(reflection, 1, matrix, line)
#     return reflected_matrix + translation

# def obfuscate(X):
#     # line = np.ones(token_embedding_weights.shape[1])*random.random() #token_embedding_weights[line_idx]
#     # translation = np.ones(token_embedding_weights.shape[1])*random.random() #token_embedding_weights[translation_idx]
#     line = np.random.normal(size=token_embedding_weights.shape[1]) #token_embedding_weights[line_idx]
#     translation = np.random.normal(size=token_embedding_weights.shape[1]) #token_embedding_weights[translation_idx]
#     # obfus_token_embedding_weights = glide_rotation(token_embedding_weights, line=line, translation=translation)
#     return Y


def obfuscate(X, line, translation):
    # line = torch.randn(X.shape[1], device=X.device)
    # translation = torch.randn(X.shape[1], device=X.device)
    line = torch.ones(X.shape[1], device=X.device) * line
    translation = torch.ones(X.shape[1], device=X.device) * translation
    reflected = X - (2 * torch.mm(X, line.unsqueeze(1)) / torch.dot(line, line)) * line
    res = reflected + translation
    return res


@dataclass
class SentinelLMsConfig(BasicDefenseConfig):
    n_glide_reflection: int = 10
    require_obfuscate: bool = True


class SentinelLMs(Defense):
    def __init__(self, config: SentinelLMsConfig=None):
        super().__init__('sentinellms')
        self.config = config
    
    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.shuffled_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .finalize_dataloader(self.shuffled_tokenizer, batch_size=batch_size)
        return dataloader

    @torch.no_grad
    def obfuscate(self):
        org_emb = self.model.get_input_embeddings().weight
        obfus_emb = org_emb.clone()
        for i in range(self.config.n_glide_reflection):
            obfus_emb = obfuscate(obfus_emb, self.line[i], self.translation[i])
        self.obfuscated_word_embeddings = obfus_emb[self.permutation]
        
    def hook_model(self):
        if self.config.require_obfuscate:
            self.obfuscate()
            self.orig_word_emb = self.model.get_input_embeddings().weight.data.detach().clone()
            self.config.require_obfuscate = False
        self.model.get_input_embeddings().weight.data = self.obfuscated_word_embeddings.type_as(self.model.get_input_embeddings().weight.data)
        return self
    
    def unhook_model(self):
        if hasattr(self, 'orig_word_emb'):
            self.model.get_input_embeddings().weight.data = self.orig_word_emb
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
        self.manager.save_tensor(self.obfuscated_word_embeddings, 'obf_word_embs.pt', branch=branch)
        self.manager.save_tensor(self.line, 'line.pt', branch=branch)
        self.manager.save_tensor(self.translation, 'translation.pt', branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        """
        if self.config is None:
            self.config = SentinelLMsConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora)
        if model_name is not None:
            self.permutation = randperm_with_fixed(self._native_tokenizer.vocab_size, 
                                                   self.filter_tokens, 
                                                   device=self.manager.device)
            self.line = torch.rand(self.config.n_glide_reflection, device=self.manager.device)
            self.translation = torch.rand(self.config.n_glide_reflection, device=self.manager.device)
        else:
            self.permutation = self.manager.load_tensor('permutation.pt', branch=branch)
            try:
                self.obfuscated_word_embeddings = self.manager.load_tensor('obf_word_embs.pt', branch=branch)
            except FileNotFoundError as e:
                logger.warning(e)
                logger.warning("Falling back to use the saved model's embeddings. This might be unexpected. Use the result in caution.")
                self.obfuscated_word_embeddings = self.model.get_input_embeddings().weight.data
            self.line = self.manager.load_tensor('line.pt', branch=branch)
            self.translation = self.manager.load_tensor('translation.pt', branch=branch)
        
        self.shuffled_tokenizer = ShuffledTokenizer(self._native_tokenizer, self.permutation.cpu().numpy())
        return self
    
    @property
    def tokenizer(self):
        return self.shuffled_tokenizer
    
    @torch.no_grad
    def shuffled_to_original(self, shuffled_ids):
        return self.permutation[shuffled_ids]