import torch

from torch.distributions.laplace import Laplace
from dataclasses import dataclass

from ..basic_defense import Defense, BasicDefenseConfig
from ...data.preprocess import DatasetProcessor
from ...utils.cte import get_hidden_layers


@dataclass
class DPNRConfig(BasicDefenseConfig):
    # model_config: PretrainedConfig
    target_layer: int = 3
    eps: float = 0.5
    word_dropout: float = 0.1

    # def __getattr__(self, name: str):
    #     """
    #     When accessing a field fails, this method will be called.
    #     """
    #     return getattr(self.model_config, name)


class DPNR(Defense):
    def __init__(self, config: DPNRConfig = None):
        super().__init__("dpnr")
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
        
        super().configure(datasets)

        return self
        
    def hook_model(self):
        # [NOTE] We apply dropout at the word embedding layer, which is consistent with DPNR paper.
        # But their implementation is inconsistent in https://github.com/xlhex/dpnlp/blob/master/model.py,
        # where they apply dropout at the output, which has already incorporated information from all words.
        self.word_dropout_handle = self.model.get_input_embeddings().register_forward_hook(self.word_dropout_hook)
        self.perturb_handle = get_hidden_layers(self.model)[self.config.target_layer-1].register_forward_hook(self.perturb_hook)
        return self
    
    def unhook_model(self):
        if self.word_dropout_handle is not None:
            self.word_dropout_handle.remove()
            self.word_dropout_handle = None
        if self.perturb_handle is not None:
            self.perturb_handle.remove()
            self.perturb_handle = None
        return self
    
    def word_dropout_hook(self, module, input, output):
        emb = output
        mask = torch.rand(emb.shape[:2]) < self.config.word_dropout
        _emb = emb.clone()
        _emb[mask] = 0
        return _emb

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

        hidden_min = torch.min(hidden, dim=-1, keepdim=True).values
        hidden_max = torch.max(hidden, dim=-1, keepdim=True).values
        hidden = (hidden - hidden_min) / (hidden_max - hidden_min + 1e-8)

        noise = self.perturbation.sample(hidden.shape).type_as(hidden)
        noisy_hidden = hidden + noise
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
        # In DPNR, the server first trains the model and dispatch the client part to clients, hence the 
        # server owns the model and the shadow model is just the real model.
        if branch is not None and branch.startswith('shadow'):
            branch = None
        if model_name is None:
            self.config = DPNRConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora)

        self.perturbation = Laplace(
            loc=torch.tensor(0, dtype=float, device=self.manager.device), 
            scale=torch.tensor(1/self.config.eps, dtype=float, device=self.manager.device)
        )
        
        return self
    
    @property
    def tokenizer(self):
        return self.native_tokenizer
