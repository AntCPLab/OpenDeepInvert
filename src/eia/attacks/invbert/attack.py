import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from transformers import AutoModelForMaskedLM, AutoModelForTokenClassification, AutoTokenizer, AutoConfig, PretrainedConfig, get_scheduler, default_data_collator, DataCollatorWithPadding, DataCollatorForTokenClassification, RobertaForSequenceClassification
from tqdm import tqdm
import random
import math
from datasets import load_dataset, Dataset
from dataclasses import dataclass
from accelerate import Accelerator
from accelerate.logging import get_logger
import gc

from ..inversion_models import InversionLM, IGNORE_ID
from ...data.glue import load_unified_dataset
from ...utils import split_weight_decay_group, word_filter
from ...utils.manager import get_manager
from ..basic_attack import Attack
from ...defenses.auto_defense import AutoDefense

logger = get_logger(__name__)

@dataclass
class InvBertConfig:
    attacker_model_name: str
    defense: str
    learning_rate: float
    n_epochs: int
    batch_size: int
    target_layer: int
    compute_metric_every: int = 10
    max_length: int = 512
    denoise: bool = False
    freeze: int = 0  # Number of layers to freeze from the bottom (0 means no freezing)
    n_shadows: int = 1  # Number of shadow defenses for round-robin training


class InvBert(Attack):
    def __init__(self, config: InvBertConfig = None):
        super().__init__('invbert')
        self.config = config
        # Multi-shadow support
        self.shadow_defenses = []      # list of shadow defense objects
        self.shadow_defense = None     # backward-compat alias (shadow_defenses[0])
        self.train_dataloaders = []    # one dataloader per shadow
        self.train_dataloader = None  # backward-compat alias (train_dataloaders[0])
    
    def configure(self, datasets, train=True):
        # Load defenses without removing layers first
        logger.info("Loading real defense...")
        self.real_defense = (
            AutoDefense
            .from_name(self.config.defense)
            .load()
            .hook_model()
            .set_mode("eval")
            .set_defend_layer(self.config.target_layer, keep_n_layers=self.config.target_layer)
        )

        needs_shadow = train

        if needs_shadow:
            self.shadow_defenses = []
            for i in range(self.config.n_shadows):
                branch_name = f'shadow-{i+1}'
                logger.info(f"Loading {branch_name} defense...")
                shadow = (
                    AutoDefense
                    .from_name(self.config.defense)
                    .load(branch=branch_name)
                    .hook_model()
                    .set_mode("eval")
                    .set_defend_layer(self.config.target_layer, keep_n_layers=self.config.target_layer)
                )
                self.shadow_defenses.append(shadow)
            self.shadow_defense = self.shadow_defenses[0]  # backward-compat

        # Input projection for hidden_state attack
        ref_defense = self.shadow_defense if needs_shadow else self.real_defense
        defense_hidden = ref_defense.model.config.hidden_size
        attacker_hidden = self.attacker_model.model.config.hidden_size
        if defense_hidden != attacker_hidden and self.attacker_model.input_proj is None:
            self.attacker_model.input_proj = nn.Linear(
                defense_hidden, attacker_hidden
            ).to(dtype=torch.bfloat16, device='cuda:0')

        # Freeze layers if specified (compatible with LoRA)
        if self.config.freeze > 0:
            self._freeze_layers(self.config.freeze)
        
        self.set_native_tokenizer(self.real_defense.native_tokenizer)
            
        with self.manager.main_process_first():
            if train:
                self.train_dataloaders = []
                for shadow in self.shadow_defenses:
                    dl = shadow.convert_dataset_to_dataloader(
                        datasets['train'], self.config.batch_size, shadow.task_info['type'], False, max_length=self.config.max_length
                    )
                    self.train_dataloaders.append(dl)
                self.train_dataloader = self.train_dataloaders[0]  # backward-compat (for denoiser)
            self.eval_dataloader = self.real_defense.convert_dataset_to_dataloader(
                datasets['validation'], self.config.batch_size, self.real_defense.task_info['type'], True, max_length=self.config.max_length, shuffle=False
            )

        if train:
            grouped_parameters = split_weight_decay_group(self.attacker_model)

            self.optimizer = torch.optim.AdamW(grouped_parameters, lr=self.config.learning_rate)

            total_train_steps = sum(len(dl) for dl in self.train_dataloaders) * self.config.n_epochs
            scheduler_steps = total_train_steps // self.manager.gradient_accumulation_steps
            self.lr_scheduler = get_scheduler(
                name='linear',
                optimizer=self.optimizer,
                num_warmup_steps=int(0.05*scheduler_steps),
                num_training_steps=scheduler_steps,
            )

            prepared_dls = []
            for dl in self.train_dataloaders:
                prepared_dls.append(self.manager.prepare(dl))
            self.train_dataloaders = prepared_dls
            self.train_dataloader = self.train_dataloaders[0]
            self.eval_dataloader, self.lr_scheduler = \
                self.manager.prepare(self.eval_dataloader, self.lr_scheduler)
            self.attacker_model, self.optimizer = self.manager.prepare(
                self.attacker_model, self.optimizer,
            )
            # Clear CUDA cache at epoch boundary to reduce fragmentation from
            # multiple shadow models running on the same GPU.
            torch.cuda.empty_cache()
        else:
            self.eval_dataloader = self.manager.prepare(self.eval_dataloader)
            self.attacker_model = self.manager.prepare(self.attacker_model)

        return self

    def forward(self, batch):
        target_hidden_states = batch['hidden_states']
        labels = batch['input_ids'].clone().detach()
        labels[word_filter(labels, self.filter_tokens)] = IGNORE_ID
        attention_mask = batch['attention_mask']
        
        outputs = self.attacker_model(
            target_hidden_states, 
            labels, 
            attention_mask=attention_mask, 
            denoise=self.config.denoise, 
            clean=batch['clean_hidden_states'])
        return outputs
    
    # def train_epoch_denoiser(self):
    #     pro_bar = tqdm(range(len(self.train_dataloader)), disable=not self.manager.is_main_process)
    #     pro_bar.set_description("Training denoising model")
    #     for step, batch in enumerate(self.train_dataloader):
    #         noisy, clean = self.shadow_defense.defend(batch)[:2]
    #         self.attacker_model.denoiser.add_batch(clean)
    #         pro_bar.update(1)

    #     self.attacker_model.denoiser.finalize()

    def train_epoch_denoiser(self):
        n_epochs = 5
        pro_bar = tqdm(range(len(self.train_dataloader) * n_epochs), disable=not self.manager.is_main_process)
        pro_bar.set_description("Training denoising model")
        for i in range(n_epochs):
            for step, batch in enumerate(self.train_dataloader):
                noisy, clean = self.shadow_defense.defend(batch)[:2]
                outputs = self.attacker_model.denoiser.forward(noisy, clean)

                loss = outputs['loss']

                self.manager.backward(loss)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                pro_bar.update(1)
                pro_bar.set_description('[loss: {:.4f}]'.format(loss.item()))
            
    
    def train_epoch(self, epoch_id=0):
        n_shadows = len(self.train_dataloaders)
        total_steps = sum(len(dl) for dl in self.train_dataloaders)
        pro_bar = tqdm(range(total_steps), disable=not self.manager.is_main_process)
        self.attacker_model.train()
        self.optimizer.zero_grad()
        total_loss = 0
        global_step = 0

        shadow_iters = [iter(dl) for dl in self.train_dataloaders]
        shadow_exhausted = [False] * n_shadows

        while not all(shadow_exhausted):
            for si in range(n_shadows):
                if shadow_exhausted[si]:
                    continue
                try:
                    batch = next(shadow_iters[si])
                except StopIteration:
                    shadow_exhausted[si] = True
                    continue

                shadow = self.shadow_defenses[si]

                with self.manager.accumulate(self.attacker_model):
                    batch['hidden_states'], batch['clean_hidden_states'] = shadow.defend(batch)[:2]

                    batch['sanitized_input_ids'] = batch['input_ids']
                    batch['input_ids'] = batch['original_input_ids']

                    outputs = self.forward(batch)
                    loss = outputs.loss

                    self.manager.backward(loss)
                    torch.nn.utils.clip_grad_norm_(self.attacker_model.parameters(), 0.5)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                    pro_bar.update(1)
                    if n_shadows > 1:
                        pro_bar.set_description(f'[s{si+1} loss: {outputs.loss.item():.4f}]')
                    else:
                        pro_bar.set_description('[loss: {:.4f}]'.format(outputs.loss.item()))

                    total_loss += loss.item()
                    self.manager.log(
                        {
                            "train/invbert-loss": total_loss / (global_step + 1),
                            "train/invbert-lr": self.lr_scheduler.get_last_lr()[0],
                        },
                        step=epoch_id * total_steps + global_step,
                    )

                    if global_step % self.config.compute_metric_every == 0:
                        preds = torch.topk(outputs.logits, k=self.max_k).indices
                        self.update_metric(batch, preds)
                        metric = self.finalize_metric(self.manager)
                        for k in list(metric.keys()):
                            v = metric.pop(k)
                            metric['train/' + k] = v
                        self.manager.log(metric, epoch_id * total_steps + global_step)

                    global_step += 1

    @torch.no_grad
    def eval(self, epoch_id=0, log=True):
        self.attacker_model.eval()
        for batch in self.eval_dataloader:
            # Get hidden states from real defense
            batch['hidden_states'], _ = self.real_defense.defend(batch)[:2]
            
            batch['sanitized_input_ids'] = batch['input_ids']
            batch['input_ids'] = batch['original_input_ids']
            self.eval_attack_sentences(batch, batch['hidden_states'])

        eval_metric = self.finalize_metric(self.manager)
        if log:
            for k, v in eval_metric.items():
                self.manager.log(
                    {
                        "eval/" + k: v,
                    },
                    step=epoch_id,
                )
        return eval_metric

    def attack(self, perturbed: torch.Tensor, attention_mask=None):
        """
        [Think] Should attacker know the attention_mask? Yes during training validation, but probably not during test (real attack).

        :param perturbed: Tensor of shape [N, L, H], N is batch size, L is sentence length, H is embedding size
        :return matches: Tensor of shape [N, L, k]
        """
        outputs = self.attacker_model.forward(perturbed, attention_mask=attention_mask, denoise=self.config.denoise)
        preds = torch.topk(outputs.logits, k=self.max_k).indices
        return preds
    
    def save(self, branch='invbert'):
        """
        Save model, tokenizer, and permutation to a preconfigured directory in the global project manager.
        """
        # Also save tokenizer so that it is convenient to use AutoTokenizer to load from the path
        self.manager.save_model(self.attacker_model, branch=branch)
        self.manager.save_json(vars(self.config), 'invbert_config.json', branch=branch)

    def load(self, model_name=None, branch='invbert'):
        if self.config is None:
            self.config = InvBertConfig(**self.manager.load_json('invbert_config.json', branch=branch))

        model_class = InversionLM.get_concrete_model(self.config.attacker_model_name)
        
        if model_name is None:
            self.attacker_model = self.manager.load_model(model_class, branch=branch)
        else:
            self.attacker_model = model_class.from_pretrained(model_name)
        
        return self
    
    def _print_param_statistics(self, stage: str):
        """
        Print parameter statistics for different components.
        
        :param stage: Stage label (e.g., "Before Freezing", "After Freezing 10 Layers")
        """
        from peft import PeftModel
        
        is_lora = isinstance(self.attacker_model.model, PeftModel)
        
        print("\n" + "="*60)
        print(f"PARAMETER STATISTICS ({stage})")
        print("="*60)
        
        if is_lora:
            base_total = 0
            base_trainable = 0
            lora_total = 0
            lora_trainable = 0
            
            for name, param in self.attacker_model.model.named_parameters():
                if 'lora_' in name:
                    lora_total += param.numel()
                    if param.requires_grad:
                        lora_trainable += param.numel()
                else:
                    base_total += param.numel()
                    if param.requires_grad:
                        base_trainable += param.numel()
            
            print(f"\n1. Model Base (excluding LoRA):")
            print(f"   Total params:     {base_total:,}")
            print(f"   Trainable params: {base_trainable:,}")
            
            print(f"\n2. LoRA Adapters:")
            print(f"   Total params:     {lora_total:,}")
            print(f"   Trainable params: {lora_trainable:,}")
        else:
            model_total = sum(p.numel() for p in self.attacker_model.model.parameters())
            model_trainable = sum(p.numel() for p in self.attacker_model.model.parameters() if p.requires_grad)
            print(f"\n1. Model (no LoRA):")
            print(f"   Total params:     {model_total:,}")
            print(f"   Trainable params: {model_trainable:,}")
            print(f"\n2. LoRA Adapters: N/A")
        
        print("="*60)
    
    def _freeze_layers(self, num_layers: int):
        """
        Freeze the first num_layers layers of the base model (compatible with LoRA).
        
        :param num_layers: Number of layers to freeze from the bottom
        """
        if num_layers <= 0:
            return
        
        from peft import PeftModel
        
        # Print before freezing
        self._print_param_statistics("Before Freezing")
        
        if isinstance(self.attacker_model.model, PeftModel):
            base_model = self.attacker_model.model.base_model.model
            is_lora = True
        else:
            base_model = self.attacker_model.model
            is_lora = False
        
        model_type = base_model.config.model_type
        if model_type in ['llama', 'mistral', 'qwen2', 'qwen3_5']:
            layers = base_model.model.layers
        elif model_type == 'bert':
            layers = base_model.bert.encoder.layer
        elif model_type == 'roberta':
            layers = base_model.roberta.encoder.layer
        else:
            layers = base_model.model.layers
        
        # Freeze specified layers
        for i in range(min(num_layers, len(layers))):
            layer = layers[i]
            for param in layer.parameters():
                param.requires_grad = False
            
            if is_lora:
                for name, module in layer.named_modules():
                    if hasattr(module, 'lora_A') or hasattr(module, 'lora_B'):
                        if hasattr(module, 'lora_A'):
                            for param in module.lora_A.parameters():
                                param.requires_grad = False
                        if hasattr(module, 'lora_B'):
                            for param in module.lora_B.parameters():
                                param.requires_grad = False
        
        # Print after freezing
        self._print_param_statistics(f"After Freezing {num_layers} Layers")
        print(f'Froze {num_layers} layers (LoRA: {is_lora})\n')