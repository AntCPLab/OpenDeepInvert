import torch
import math

from torch.distributions.laplace import Laplace
from dataclasses import dataclass

from ..basic_defense import Defense, BasicDefenseConfig
from ...data.preprocess import DatasetProcessor
from ...utils.cte import get_hidden_layers
from .dp_noise import matrix_gaussian_noise, get_noise_multiplier




def add_noise(embeddings, noise_factor=0.5, norm_c=1.0):
    """
    Taken from: https://github.com/xiangyue9607/DP-Forward/dp_noise.py
    """
    embeddings = _max_norm_clip(embeddings, norm_c)
    noise_embeds = noise_factor * torch.normal(mean=0, std=1, size=embeddings.shape, dtype=embeddings.dtype, device=embeddings.device)
    embeddings = noise_embeds + embeddings
    return embeddings


def _max_norm_clip(embeddings, norm_c=1.0):
    """
    Taken from: https://github.com/xiangyue9607/DP-Forward/dp_noise.py
    """
    shape = embeddings.shape
    embeddings = embeddings.reshape(shape[0], -1)
    total_norm = torch.norm(embeddings, dim=-1)
    clip_coef = norm_c / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    embeddings = torch.multiply(embeddings, clip_coef_clamped.unsqueeze(-1))
    embeddings = embeddings.reshape(shape)

    return embeddings



@dataclass
class DPForwardConfig(BasicDefenseConfig):
    # model_config: PretrainedConfig
    target_layer: int = 3
    eps: float = 8
    delta: float = 1e-5
    norm_c: float = 1.0
    noise_factor: float = None

    # def __getattr__(self, name: str):
    #     """
    #     When accessing a field fails, this method will be called.
    #     """
    #     return getattr(self.model_config, name)


class DPForward(Defense):
    def __init__(self, config: DPForwardConfig = None):
        super().__init__("dpforward")
        self.config = config
        self.perturb_handle = None

    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.native_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .finalize_dataloader(self.native_tokenizer, batch_size=batch_size)
        return dataloader

    def configure(self, datasets):
        assert(self.config.target_layer > 0)

        self.config.noise_factor = get_noise_multiplier(self.config.eps, self.config.delta, epoch=self.config.n_epochs, batch_size=1, dataset_size=len(datasets['train']))
        print("Noise factor: ", self.config.noise_factor)
        
        super().configure(datasets)

        return self
        
    def hook_model(self):
        self.perturb_handle = get_hidden_layers(self.model)[self.config.target_layer-1].register_forward_hook(self.perturb_hook)
        return self
    
    def unhook_model(self):
        if self.perturb_handle is not None:
            self.perturb_handle.remove()
            self.perturb_handle = None
        return self
    
    def perturb_hook(self, module, input, output):
        """
        :param output: tuple(hidden_states, attn_probs)
        """
        if isinstance(output, tuple):
            hidden = output[0]
        elif isinstance(output, torch.Tensor):
            hidden = output
        else:
            raise NotImplementedError(f"Hook not implemented for output type {type(output)}")

        noisy_hidden = add_noise(hidden, self.config.noise_factor, self.config.norm_c)
        module._orig_hidden = hidden

        if isinstance(output, tuple):
            return (noisy_hidden, *output[1:])
        elif isinstance(output, torch.Tensor):
            return noisy_hidden
        else:
            raise NotImplementedError(f"Hook not implemented for output type {type(output)}")

    @torch.no_grad
    def eval(self, epoch_id=0):
        return super().eval(self.eval_dataloader, epoch_id=epoch_id)
    
    def save(self, branch=None):
        """
        Save model, tokenizer to a preconfigured directory in the global project manager.
        """
        # Also save tokenizer so that it is convenient to use AutoTokenizer to load from the path
        self.manager.save_model(self.model, tokenizer=self.native_tokenizer, branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        """
        # In DPForward, the shadow model is just the real model.
        if branch is not None and branch.startswith('shadow'):
            branch = None
        if model_name is None:
            self.config = DPForwardConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora)

        # self.noise_factor = matrix_gaussian_noise(self.config.eps, self.config.delta, 1)
        # self.noise_factor = 0.3368
        
        return self
    
    @property
    def tokenizer(self):
        return self.native_tokenizer
