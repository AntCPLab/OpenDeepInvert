import os
from accelerate import Accelerator
from accelerate.utils import set_seed, ProjectConfiguration
import shutil
from datetime import datetime
import json
import torch
from peft import LoraConfig, get_peft_model, PeftModel, PeftConfig
from accelerate.logging import get_logger

from ..utils import ensure_special_tokens

logger = get_logger(__name__)


class ProjectManager(Accelerator):
    def __init__(self, app_name, model_name, task, output_base_dir, saved_epochs = 1, gradient_acc=1, seed=0):
        self.full_project_name = f'{app_name}-{model_name}-{task}'
        self.model_name = model_name
        super().__init__(log_with='tensorboard', 
                         project_config=ProjectConfiguration(logging_dir=f'runs/{self.full_project_name}'),
                         gradient_accumulation_steps=gradient_acc,
                         cpu=False if torch.cuda.is_available() else True)
        self.output_base_dir = os.path.join(output_base_dir, self.full_project_name)
        if super().is_main_process:
            if self.output_base_dir is not None:
                os.makedirs(self.output_base_dir, exist_ok=True)
        super().wait_for_everyone()

        self.saved_epochs = saved_epochs
        self.seed = seed
        set_seed(seed)
    
    def init_trackers(self, branch=None):
        os.makedirs(self.project_configuration.logging_dir, exist_ok=True)
        now = datetime.now().isoformat(timespec='minutes').replace(':', '')
        run_name = f"{now}-{branch}" if branch is not None else f"{now}"
        super().init_trackers(project_name=run_name)
        return self

    def get_branch_dir(self, branch, make_new=False):
        if branch is None:
            d = self.output_base_dir
        else:
            d = os.path.join(self.output_base_dir, branch)
            if make_new:
                os.makedirs(d, exist_ok=True)
        return d

    def load_epoch(self, epoch, branch=None):
        in_dir = self.get_branch_dir(branch)
        in_dir = os.path.join(in_dir, f"epoch_{epoch}")
        self.load_state(in_dir)

    def save_epoch(self, epoch, branch=None):
        out_dir = self.get_branch_dir(branch, make_new=True)
        epoch_dir = os.path.join(out_dir, f"epoch_{epoch}")
        outdated_dir = os.path.join(out_dir, f"epoch_{epoch-self.saved_epochs}")
        if os.path.exists(outdated_dir):
            shutil.rmtree(outdated_dir)
        if os.path.exists(epoch_dir):
            shutil.rmtree(epoch_dir)

        self.save_state(output_dir=epoch_dir)

    def save_model(self, model, tokenizer=None, branch=None):
        out_dir = self.get_branch_dir(branch, make_new=True)

        if super().is_main_process:
            super().unwrap_model(model).save_pretrained(
                out_dir, save_function=super().save
            )
            if tokenizer is not None:
                tokenizer.save_pretrained(out_dir)

    def load_model(self, model_cls, tokenizer_cls=None, branch=None, **kwargs):
        in_dir = self.get_branch_dir(branch)

        model = model_cls.from_pretrained(in_dir, **kwargs)
        if tokenizer_cls is not None:
            tokenizer = tokenizer_cls.from_pretrained(in_dir)
            return model, tokenizer
        else:
            return model
        
    def load_peft_model(self, model_cls, tokenizer_cls, branch=None, **kwargs):
        in_dir = self.get_branch_dir(branch)

        logger.info(f"Loading PEFT config from {in_dir}")
        lora_cfg = PeftConfig.from_pretrained(in_dir)
        base = model_cls.from_pretrained(
            lora_cfg.base_model_name_or_path,
            **kwargs
        )
        tokenizer = tokenizer_cls.from_pretrained(in_dir)
        ensure_special_tokens(tokenizer, base)

        model = PeftModel.from_pretrained(base, in_dir)
        
        return model, tokenizer

    def save_json(self, obj, file_name, branch=None):
        out_dir = self.get_branch_dir(branch, make_new=True)

        if super().is_main_process:
            with open(os.path.join(out_dir, file_name), "w") as f:
                json.dump(obj, f, indent=2)

    def load_json(self, file_name, branch=None):
        in_dir = self.get_branch_dir(branch)

        with open(os.path.join(in_dir, file_name), 'r') as f:
            data = json.load(f)
        return data
    
    def save_tensor(self, obj, file_name, branch=None):
        """Save a tensor (or any picklable object) via torch.save."""
        out_dir = self.get_branch_dir(branch, make_new=True)

        if super().is_main_process:
            final_file = os.path.join(out_dir, file_name)
            # Move to CPU if it's a single tensor; otherwise save as-is.
            if isinstance(obj, torch.Tensor):
                obj = obj.cpu()
            super().save(obj, final_file)

    def load_tensor(self, file_name, branch=None):
        in_dir = self.get_branch_dir(branch)

        final_file = os.path.join(in_dir, file_name)
        tensor = torch.load(final_file, map_location=self.device)
        return tensor


_singleton = None

def get_manager(cfg=None) -> ProjectManager:
    global _singleton
    if _singleton is None:
        if cfg is None:
            raise ValueError("Must provide cfg to initialize a singleton")
        _singleton = ProjectManager(cfg['app_name'],
                                    cfg['model_name'],
                                    cfg['task'],
                                    cfg['output_base_dir'],
                                    cfg['saved_epochs'],
                                    cfg['gradient_acc'],
                                    cfg['seed'])

    return _singleton

    
