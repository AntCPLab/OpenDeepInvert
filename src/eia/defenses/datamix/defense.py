import torch

from torch.distributions.laplace import Laplace
from dataclasses import dataclass

from ..basic_defense import Defense, BasicDefenseConfig
from ...data.preprocess import DatasetProcessor
from ...utils.cte import get_hidden_layers


@dataclass
class DatamixConfig(BasicDefenseConfig):
    target_layer: int = 3
    k: int = 2


class Datamix(Defense):
    def __init__(self, config: DatamixConfig = None):
        super().__init__("datamix")
        self.config = config

    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.native_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .finalize_dataloader(self.native_tokenizer, batch_size=batch_size)
        return dataloader

    def configure(self, datasets):
        assert(self.config.target_layer > 0)
        
        super().configure(datasets)

        return self
        
    def hook_model(self):
        self.mix_handle = get_hidden_layers(self.model)[self.config.target_layer-1].register_forward_hook(self.mix_hook)
        self.demix_handle = get_hidden_layers(self.model)[-1].register_forward_hook(self.demix_hook)
        return self
    
    def unhook_model(self):
        if self.mix_handle is not None:
            self.mix_handle.remove()
            self.demix_handle.remove()
            self.mix_handle = None
            self.demix_handle = None
        return self

    def mix_hook(self, module, input, output):
        """
        :param output: tuple(hidden_states, attn_probs)
        """
        if isinstance(output, tuple):
            hidden = output[0]
        elif isinstance(output, torch.Tensor):
            hidden = output
        else:
            raise NotImplementedError(f"Hook not implemented for output type {type(output)}")

        all_inverse_matrix = ()
        mix_size = self.config.k
        mix_range = hidden.size()[0] if hidden.size()[0] % self.config.k == 0 else hidden.size()[0] - (hidden.size()[0] % self.config.k)
        mix_hidden = torch.clone(hidden)
        for idx in range(0, mix_range, mix_size):
            r1 = 0.3 
            r2 = 1 - r1
            w = (r1 - r2) * torch.rand(mix_size, mix_size, device=hidden.device) + r2
            while torch.linalg.det(w) == 0:
                w = (r1 - r2) * torch.rand(mix_size, mix_size, device=hidden.device) + r2
            w = (w / w.sum(dim=1, keepdim=True))
            inv_w = torch.inverse(w)
            all_inverse_matrix = all_inverse_matrix + (inv_w,)
            mix_hidden[idx:idx+mix_size] = torch.einsum('bi,ijk->bjk', w, hidden[idx:idx+mix_size])

        module._orig_hidden = hidden
        self.all_inverse_matrix = all_inverse_matrix

        if isinstance(output, tuple):
            return (mix_hidden, *output[1:])
        elif isinstance(output, torch.Tensor):
            return mix_hidden
        else:
            raise NotImplementedError(f"Hook not implemented for output type {type(output)}")
    
    def demix_hook(self, module, input, output):
        """
        :param output: tuple(hidden_states, attn_probs)
        """
        if isinstance(output, tuple):
            hidden = output[0]
        elif isinstance(output, torch.Tensor):
            hidden = output
        else:
            raise NotImplementedError(f"Hook not implemented for output type {type(output)}")

        mix_size = self.config.k
        mix_range = hidden.size()[0] if hidden.size()[0] % self.config.k == 0 else hidden.size()[0] - (hidden.size()[0] % self.config.k)
        demix_hidden = torch.clone(hidden)
        for matrix_idx, idx in enumerate(range(0, mix_range, mix_size)):
            inv_w = self.all_inverse_matrix[matrix_idx].to(hidden.device)
            demix_hidden[idx:idx+mix_size] = torch.einsum('bi,ijk->bjk', inv_w, hidden[idx:idx+mix_size])

        if isinstance(output, tuple):
            return (demix_hidden, *output[1:])
        elif isinstance(output, torch.Tensor):
            return demix_hidden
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
        if branch is not None and branch.startswith('shadow'):
            branch = None
        if model_name is None:
            self.config = DatamixConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora)
        
        return self
    
    @property
    def tokenizer(self):
        return self.native_tokenizer
