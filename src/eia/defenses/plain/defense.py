import torch
from dataclasses import dataclass
from ..basic_defense import Defense, BasicDefenseConfig
from ...data.preprocess import DatasetProcessor


@dataclass
class PlainConfig(BasicDefenseConfig):
    pass


class Plain(Defense):
    def __init__(self, config: PlainConfig=None):
        super().__init__('plain')
        self.config = config

    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.native_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .finalize_dataloader(self.native_tokenizer, batch_size=batch_size, shuffle=kwargs.get('shuffle', True))
        return dataloader
                
    @torch.no_grad
    def eval(self, epoch_id=0):
        return super().eval(self.eval_dataloader, epoch_id=epoch_id)
    
    def save(self, branch=None):
        """
        Save model, tokenizer, and permutation to a preconfigured directory in the global project manager.
        """
        # Also save tokenizer so that it is convenient to use AutoTokenizer to load from the path
        self.manager.save_model(self.model, tokenizer=self.tokenizer, branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None, **kwargs):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        :param kwargs: Extra kwargs passed to ``from_pretrained`` (e.g. ``attn_implementation``).
        """
        if branch is not None and branch.startswith('shadow'):
            branch = None
        if self.config is None:
            self.config = PlainConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora, **kwargs)
        
        return self
    
    @property
    def tokenizer(self):
        return self._native_tokenizer