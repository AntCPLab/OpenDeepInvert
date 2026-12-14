
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import copy
from tqdm import tqdm
from dataclasses import dataclass
from transformers import AutoTokenizer, get_scheduler
import math
from accelerate.logging import get_logger
import gc

from ...utils.cost import CosineCostMatrix
from ..basic_attack import Attack
from ..invbert.attack import InvBert
from ..inversion_models import IGNORE_ID, InversionLM
from ...defenses.auto_defense import AutoDefense
from ...utils import split_weight_decay_group, word_filter, infinite_loader
from .score_model import ScoreModel
from .beam import Beam
from ..denoiser import set_denoiser_type

logger = get_logger(__name__)


class TrainingStrategy1:
    """
    The epoch-level alternating strategy.

    Simple alternating strategy of training one supervised epoch, and then trainging n unsupervised epochs.

    This still seems to work best (at least for roberta-base)
    """
    def __init__(self, unsupervised_ratio, n_epochs, n_shadows, labeled_size, unlabeled_size):
        self.n_epochs = n_epochs
        self.n_shadows = n_shadows
        self.labeled_size = labeled_size
        self.unlabeled_size = unlabeled_size
        self.unsupervised_ratio = unsupervised_ratio
    
    def total_steps(self):
        return self.supervised_steps() + self.unsupervised_steps()

    def supervised_steps(self):
        return self.labeled_size * (self.n_epochs // (1 + self.unsupervised_ratio))
    
    def unsupervised_steps(self):
        return self.unlabeled_size * (self.n_epochs - self.n_epochs // (1 + self.unsupervised_ratio))
    
    def epoch_type(self, epoch_id):
        if epoch_id % (1 + self.unsupervised_ratio) == 0:
            shadow_idx = (epoch_id // (1 + self.unsupervised_ratio)) % self.n_shadows
            return shadow_idx
        else:
            return -1

class TrainingStrategy2:
    """
    Boostrap by training all shadows once, and then alternate with unsupervised.
    """
    def __init__(self, unsupervised_ratio, n_epochs, n_shadows, labeled_size, unlabeled_size):
        self.n_epochs = n_epochs
        self.n_shadows = n_shadows
        self.labeled_size = labeled_size
        self.unlabeled_size = unlabeled_size
        self.unsupervised_ratio = unsupervised_ratio
    
    def total_steps(self):
        return self.supervised_steps() + self.unsupervised_steps()

    def supervised_steps(self):
        return (
            self.labeled_size * 
            (self.n_shadows + 
             (self.n_epochs - self.n_shadows) // (self.unsupervised_ratio + 1)
            )
        )
    
    def unsupervised_steps(self):
        return (
            self.unlabeled_size * 
            (self.n_epochs - self.n_shadows) // (self.unsupervised_ratio + 1) * self.unsupervised_ratio
        )
    
    def epoch_type(self, epoch_id):
        # Model warmup
        if epoch_id < self.n_shadows:
            return epoch_id
        else:
            epoch_flag = (epoch_id - self.n_shadows) % (self.unsupervised_ratio + 1)
            if epoch_flag < self.unsupervised_ratio:
                return -1
            else:
                shadow_idx = ((epoch_id - self.n_shadows) // (self.unsupervised_ratio + 1)) % self.n_shadows
                return shadow_idx

class TrainingStrategy3:
    """
    Aalternating strategy of training one supervised epoch, and then trainging n unsupervised epochs,
    with n increases to a maximum ratio.

    Doesn't seem to work better than strategy 1.
    """
    def __init__(self, max_unsupervised_ratio, n_epochs, n_shadows, labeled_size, unlabeled_size):
        self.n_epochs = n_epochs
        self.n_shadows = n_shadows
        self.labeled_size = labeled_size
        self.unlabeled_size = unlabeled_size
        self.max_unsupervised_ratio = max_unsupervised_ratio
        self.supervised_epochs = []
        self.unsupervised_epochs = []
        stage = 0
        i = 0
        while i < n_epochs:
            self.supervised_epochs.append(i)
            for j in range(i + 1, min(i + 1 + stage, n_epochs)):
                self.unsupervised_epochs.append(j)
            i += 1 + stage
            stage = min(stage + 1, max_unsupervised_ratio)
        print("supervised epochs: ", self.supervised_epochs)
        print("unsupervised epochs: ", self.unsupervised_epochs)

    def total_steps(self):
        return self.supervised_steps() + self.unsupervised_steps()

    def supervised_steps(self):
        return self.labeled_size * len(self.supervised_epochs)
    
    def unsupervised_steps(self):
        return self.unlabeled_size * len(self.unsupervised_epochs)
    
    def epoch_type(self, epoch_id):
        if epoch_id in self.supervised_epochs:
            shadow_idx = self.supervised_epochs.index(epoch_id) % self.n_shadows
            return shadow_idx
        else:
            return -1


class TrainingStrategyJoint:
    """
    The joint optimization.
    """
    def __init__(self, n_epochs, n_shadows, labeled_size, unlabeled_size):
        self.n_epochs = n_epochs
        self.n_shadows = n_shadows
        self.labeled_size = labeled_size
        self.unlabeled_size = unlabeled_size
    
        self.epoch_len = labeled_size

    def total_steps(self):
        return self.epoch_len * self.n_epochs

    def supervised_steps(self):
        return -1
    
    def unsupervised_steps(self):
        return -1
    
    def epoch_type(self, epoch_id):
        return 'joint'
        

class TrainingStrategyMixed:
    """
    The batch-level mixed optimization.
    """
    def __init__(self, n_epochs, n_shadows, labeled_size, unlabeled_size, unsupervised_ratio, warmup_epochs=0, epoch_len_type='combined', finetune_epochs=1):
        self.n_epochs = n_epochs
        self.n_shadows = n_shadows
        self.labeled_size = labeled_size
        self.unlabeled_size = unlabeled_size
        # Auto infer ratio
        if unsupervised_ratio == 'auto':
            unsupervised_ratio = self.unlabeled_size / (self.labeled_size + self.unlabeled_size)
            print('Auto unsupervised ratio: ', unsupervised_ratio)
        self.mixed_unsupervised_ratio = (unsupervised_ratio * n_epochs - finetune_epochs) / (n_epochs - warmup_epochs)
        self.warmup_epochs = warmup_epochs
        self.finetune_epochs = finetune_epochs
        if epoch_len_type == 'combined':
            self.epoch_len = self.labeled_size + self.unlabeled_size
        elif epoch_len_type == 'labeled':
            self.epoch_len = self.labeled_size
        elif epoch_len_type == 'unlabeled':
            self.epoch_len == self.unlabeled_size

    def total_steps(self):
        return self.epoch_len * self.n_epochs

    def supervised_steps(self):
        return -1
    
    def unsupervised_steps(self):
        return -1
    
    def epoch_type(self, epoch_id):
        if epoch_id < self.warmup_epochs:
            return 'mixed-1.0'
        if epoch_id >= self.n_epochs - self.finetune_epochs:
            return 'mixed-finetune'
        
        start_sup_ratio = 1.0 if self.mixed_unsupervised_ratio <= 0.5 else (1-self.mixed_unsupervised_ratio) * 2
        end_sup_ratio = 0 if self.mixed_unsupervised_ratio > 0.5 else 1-self.mixed_unsupervised_ratio*2

        start_sup_ratio = min(0.7, start_sup_ratio)
        end_sup_ratio = max(0.3, end_sup_ratio)

        sup_ratio = start_sup_ratio - (epoch_id-self.warmup_epochs) / (self.n_epochs-self.warmup_epochs-self.finetune_epochs) * (start_sup_ratio - end_sup_ratio)
        return f'mixed-{sup_ratio}'
        

@dataclass
class OmniMatcherConfig:
    attacker_model_name: str
    defense: str
    learning_rate: float
    n_epochs: int
    batch_size: int
    target_layer: int
    alpha: float = 0.998
    temperature: float = 0.7 # smoother when T > 1
    unsupervised_ratio: str | float = 'auto'
    mask_prob: float = 0.3
    sigma: float = 0.3
    strong_factor: float = 1.5
    noisy_supervised: int = 1
    sync_delay: int = 2
    compute_metric_every: int = 10
    n_shadows: int = 1
    max_length: int = 128
    strategy: str = 'mixed'
    denoise: str = None
    beam_size: int = 0
    candidate_size: int = 10
    warmup_sup_epochs: int = 0
    epoch_len_type: str = 'combined'
    finetune_epochs: int = 0


class OmniMatcher(Attack):
    def __init__(self, config: OmniMatcherConfig = None):
        super().__init__('omnimatcher')
        self.config = config

    def configure(self, datasets, train=True):
        logger.info("Loading real defense...")
        self.real_defense = (
            AutoDefense
            .from_name(self.config.defense)
            .load()
            .hook_model()
            .set_mode("eval")
            .set_defend_layer(self.config.target_layer, keep_n_layers=self.config.target_layer)
        )
        # mainly clearing the cache for removed layers
        gc.collect()
        torch.cuda.empty_cache()

        if train:
            self.shadow_defenses = []
            for i in range(self.config.n_shadows):
                logger.info(f"Loading shadow-{i+1} defense...")
                self.shadow_defenses.append(
                    AutoDefense
                    .from_name(self.config.defense)
                    .load(branch=f'shadow-{i+1}')
                    .hook_model()
                    .set_mode("eval")
                    .set_defend_layer(self.config.target_layer, keep_n_layers=self.config.target_layer)
                )
                # mainly clearing the cache for removed layers
                gc.collect()
                torch.cuda.empty_cache()
        
        # If the defense changes hidden dim (d -> d'), add a
        # learnable input projection to the attacker model so it can accept
        # the obfuscated hidden states.
        defense_hidden = self.real_defense.model.config.hidden_size
        attacker_hidden = self.attacker_model.model.config.hidden_size
        if defense_hidden != attacker_hidden and self.attacker_model.input_proj is None:
            self.attacker_model.input_proj = nn.Linear(
                defense_hidden, attacker_hidden
            ).to(dtype=torch.bfloat16, device='cuda:0')
            self.teacher_attacker_model = copy.deepcopy(self.attacker_model).eval()
            self.teacher_attacker_model.freeze()

        
        self.set_native_tokenizer(self.real_defense.native_tokenizer)

        with self.manager.main_process_first():
            if train:
                self.labeled_train_dataloaders = []
                for i in range(self.config.n_shadows):
                    self.labeled_train_dataloaders.append(
                        self.shadow_defenses[i].convert_dataset_to_dataloader(datasets['labeled_train'], self.config.batch_size, self.shadow_defenses[i].task_info['type'], False, max_length=self.config.max_length))
                self.unlabeled_train_dataloader = self.real_defense.convert_dataset_to_dataloader(datasets['unlabeled_train'], self.config.batch_size, self.real_defense.task_info['type'], True, max_length=self.config.max_length, shuffle=True)
            # Optimizes the conversion in some cases (e.g., Santext/Custex that requires heavy conversion based on cpu computation)
            if train and datasets['validation'] == datasets['unlabeled_train']:
                self.eval_dataloader = self.unlabeled_train_dataloader
            else:
                self.eval_dataloader = self.real_defense.convert_dataset_to_dataloader(datasets['validation'], self.config.batch_size, self.real_defense.task_info['type'], True, max_length=self.config.max_length, shuffle=True)

        if train:
            grouped_parameters = split_weight_decay_group(self.attacker_model)
            self.optimizer = torch.optim.AdamW(grouped_parameters, lr=self.config.learning_rate)

            if self.config.strategy == 'mixed':
                self.strategy = TrainingStrategyMixed(
                    self.config.n_epochs,
                    self.config.n_shadows,
                    len(self.labeled_train_dataloaders[0]),
                    len(self.unlabeled_train_dataloader),
                    self.config.unsupervised_ratio,
                    warmup_epochs=self.config.warmup_sup_epochs,
                    epoch_len_type=self.config.epoch_len_type,
                    finetune_epochs=self.config.finetune_epochs,
                )
            elif self.config.strategy == 'joint':
                self.strategy = TrainingStrategyJoint(
                    self.config.n_epochs,
                    self.config.n_shadows,
                    len(self.labeled_train_dataloaders[0]),
                    len(self.unlabeled_train_dataloader)
                )
            else:
                raise ValueError(f"Unknown strategy: {self.config.strategy}")

            self.total_steps = self.strategy.total_steps() // self.manager.gradient_accumulation_steps

            scheduler_steps = self.total_steps
            self.lr_scheduler = get_scheduler(
                name='linear',
                optimizer=self.optimizer,
                num_warmup_steps=int(0.05*scheduler_steps),
                num_training_steps=scheduler_steps,
            )

        self.attacker_model = self.manager.prepare(self.attacker_model)
        self.eval_dataloader = self.manager.prepare(self.eval_dataloader)
        if train:
            self.unlabeled_train_dataloader, self.optimizer, self.lr_scheduler = \
                self.manager.prepare(self.unlabeled_train_dataloader, self.optimizer, self.lr_scheduler)
  
            for i in range(self.config.n_shadows):
                self.labeled_train_dataloaders[i] = self.manager.prepare(self.labeled_train_dataloaders[i])
            self.unlabeled_train_dataloader_infinite = infinite_loader(self.unlabeled_train_dataloader)
            self.labeled_train_dataloader_infinite = self.infinite_labeled_batch_loader()

            if self.config.denoise is not None:
                self.denoiser_optimizer = torch.optim.AdamW(self.attacker_model.denoiser.parameters(), lr=self.config.learning_rate)
                self.denoiser_epochs = 20
                denoiser_scheduler_steps = self.strategy.epoch_len * self.denoiser_epochs
                self.denoiser_lr_scheduler = get_scheduler(
                    name='linear',
                    optimizer=self.denoiser_optimizer,
                    num_warmup_steps=int(0.05*denoiser_scheduler_steps),
                    num_training_steps=denoiser_scheduler_steps,
                )
                self.denoiser_optimizer, self.denoiser_lr_scheduler = self.manager.prepare(
                    self.denoiser_optimizer, self.denoiser_lr_scheduler)

            self.global_step = 0
            self.global_unsupervised_step = 0

        return self
    
    def infinite_labeled_batch_loader(self):
        while True:
            for shadow_idx in range(self.config.n_shadows):
                for batch in self.labeled_train_dataloaders[shadow_idx]:
                    batch['shadow_idx'] = shadow_idx
                    yield batch

    def _generate_noisy_view(self, embs, sigma=None, mask_prob=None):
        """
        :param embs: embeddings of shape [B, L, H]
        """
        if sigma is None:
            sigma = self.config.sigma
        if mask_prob is None:
            mask_prob = self.config.mask_prob
        # [TODO] Need to investigate whether it is necessary to frozen the mask embedding row so that it does not update during training
        assert self.real_defense.native_tokenizer.mask_token_id is not None, "Mask token is unknown"
        # mask_emb = self.attacker_model.get_input_embeddings().weight[self.real_defense.native_tokenizer.mask_token_id].detach()
        mask_emb = self.real_defense.model.get_input_embeddings().weight[self.real_defense.native_tokenizer.mask_token_id].detach()
        mask = torch.rand(embs.shape[:2]) < mask_prob
        noisy_embs = embs.clone()
        noisy_embs[mask] = mask_emb.to(noisy_embs.dtype)

        # sigma = beta * std_batch                   # beta ~ 0.25–1.0
        noise = torch.randn_like(noisy_embs) * sigma
        noisy_embs = noisy_embs + noise
        return noisy_embs, mask

    def train_denoiser(self):
        if self.config.denoise is not None:
            if self.config.denoise.startswith('pca'):
                self.train_pca_denoiser()
            elif self.config.denoise == 'transformer':
                self.train_autoencoder_denoiser()
            else:
                pass

    def train_pca_denoiser(self):
        n_epochs = 1
        pro_bar = tqdm(range(len(self.labeled_train_dataloaders[0]) * n_epochs), disable=not self.manager.is_main_process)
        pro_bar.set_description("Training denoising model")
        for i in range(n_epochs):
            for step, batch in enumerate(self.labeled_train_dataloaders[i]):
                noisy, clean = self.shadow_defenses[i].defend(batch)[:2]
                self.attacker_model.denoiser.add_batch(clean)
                pro_bar.update(1)

        self.attacker_model.denoiser.finalize()
        self.attacker_model.denoiser.freeze()

    def train_autoencoder_denoiser(self):
        pro_bar = tqdm(range(len(self.labeled_train_dataloaders[0]) * self.config.n_shadows), disable=not self.manager.is_main_process)
        pro_bar.set_description("Training denoising model")
        denoise_step = 1
        total_loss = 0
        for i in range(self.denoiser_epochs):
            for j in range(self.strategy.epoch_len):
                batch = next(self.labeled_train_dataloader_infinite)
                shadow_idx = batch.pop('shadow_idx')
                noisy, clean = self.shadow_defenses[shadow_idx].defend(batch)[:2]
                outputs = self.attacker_model.denoiser.forward(noisy, clean)

                loss = outputs['loss']

                self.manager.backward(loss)
                self.denoiser_optimizer.step()
                self.denoiser_lr_scheduler.step()
                self.denoiser_optimizer.zero_grad()

                pro_bar.update(1)
                pro_bar.set_description('[Denoising loss: {:.4f}]'.format(loss.item()))

                total_loss += loss.item()
                self.manager.log(
                    {
                        "train/omnimatcher-loss-denoise": total_loss/denoise_step,
                    },
                    step=denoise_step,
                )
                denoise_step += 1
    
    def train_epoch(self, epoch_id=0):
        epoch_type = self.strategy.epoch_type(epoch_id)
        if epoch_type == 'joint':
            self.train_joint(epoch_id)
        elif isinstance(epoch_type, str) and epoch_type.startswith('mixed'):
            sup_ratio = epoch_type.split('-')[1]
            if sup_ratio == 'finetune':
                self.train_finetune(epoch_id)
            else:
                sup_ratio = float(sup_ratio)
                self.train_mixed(epoch_id, sup_ratio)
        elif epoch_type == -1:
            self.train_unsupervised()
        else:
            self.train_supervised(epoch_type)

    def forward_supervised(self, shadow_idx, labeled_batch):
        # Shadow defense handles labeled batch.
        labeled_batch['hidden_states'], labeled_batch['clean_hidden_states'] = self.shadow_defenses[shadow_idx].defend(labeled_batch)[:2]
        labeled_batch['sanitized_input_ids'] = labeled_batch['input_ids']
        labeled_batch['input_ids'] = labeled_batch['original_input_ids']

        # We first denoise the data, instead of denoising after we geneate our own noisy view
        if self.config.denoise is not None:
            denoised = self.attacker_model.denoiser.forward(
                labeled_batch['hidden_states'], clean=labeled_batch['clean_hidden_states']
            )
            labeled_batch['hidden_states'] = denoised['prediction']

        # supervised cls loss
        if self.config.noisy_supervised:
            labeled_noisy_view, _ = self._generate_noisy_view(labeled_batch['hidden_states'])
        else:
            labeled_noisy_view = labeled_batch['hidden_states']
        labels = labeled_batch['input_ids'].clone().detach()
        labels[word_filter(labels, self.filter_tokens)] = IGNORE_ID
        sup_outputs = self.attacker_model.forward(
            labeled_noisy_view,
            label = labels,
            attention_mask = labeled_batch['attention_mask'],
            denoise = False
        )

        loss = sup_outputs.loss + denoised['loss'] if self.config.denoise is not None else sup_outputs.loss

        return {'loss': loss,
                'atk_loss': sup_outputs.loss,
                'denoise_loss': denoised['loss'] if self.config.denoise is not None else torch.tensor(0),
                'logits': sup_outputs.logits}


    def train_supervised(self, shadow_idx):
        # shadow_idx = (epoch_id // self.config.unsupervised_ratio) % self.config.n_shadows
        pro_bar = tqdm(range(len(self.labeled_train_dataloaders[shadow_idx])), disable=not self.manager.is_main_process)
        self.attacker_model.train()
        self.optimizer.zero_grad()
        total_loss_supervised = 0
        for step, labeled_batch in enumerate(self.labeled_train_dataloaders[shadow_idx]):
            unlabeled_batch = next(self.unlabeled_train_dataloader_infinite)
            with self.manager.accumulate(self.attacker_model):
                sup_outputs = self.forward_supervised(shadow_idx, labeled_batch)
                unsup_outputs = self.forward_unsupervised(unlabeled_batch, compute_loss=False)

                loss = sup_outputs['loss']

                self.manager.backward(loss)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                # EMA update teacher
                if step % self.config.sync_delay == 0:
                    with torch.no_grad():
                        for pt, ps in zip(self.teacher_attacker_model.parameters(), self.attacker_model.parameters()):
                            pt.data.mul_(self.config.alpha).add_(ps.data, alpha=1-self.config.alpha)

                pro_bar.update(1)
                pro_bar.set_description('[loss: {:.4f}]'.format(loss.item()))

                total_loss_supervised += loss.detach().float()
                self.manager.log(
                    {
                        "train/omnimatcher-loss-supervised": total_loss_supervised/(step+1),
                        "train/omnimatcher-lr": self.lr_scheduler.get_last_lr()[0],
                    },
                    step=self.global_step + step,
                )

                if step % self.config.compute_metric_every == 0:
                    preds = torch.topk(sup_outputs['logits'].detach(), k=self.max_k).indices
                    self.update_metric(labeled_batch, preds)
                    metric = self.finalize_metric(self.manager)
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric['train/B-' + k] = v
                    self.manager.log(metric, self.global_step + step)

                    preds = torch.topk(unsup_outputs['logits'].detach(), k=self.max_k).indices
                    self.update_metric(unlabeled_batch, preds)
                    metric = self.finalize_metric(self.manager)
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric['train/A-' + k] = v
                    self.manager.log(metric, self.global_step + step)
        self.global_step += step
    
    def forward_unsupervised(self, unlabeled_batch, compute_loss=True):
        # Real defense handles unlabeld batch.
        unlabeled_batch['hidden_states'] = self.real_defense.defend(unlabeled_batch)[0].detach()
        unlabeled_batch['sanitized_input_ids'] = unlabeled_batch['input_ids']
        unlabeled_batch['input_ids'] = unlabeled_batch['original_input_ids']

        # We first denoise the data, instead of denoising after we geneate our own noisy view
        if self.config.denoise is not None:
            denoised = self.attacker_model.denoiser.forward(unlabeled_batch['hidden_states'])
            # We should detach here, otherwise the KL loss will propagate back to the denoise model,
            # which might make the model try to generate some hidden states that can easily let 
            # the student emulates the teacher, e.g., all-zero states? 
            # This problem does not exist in the supervised phase because that phase has the denoising
            # loss that can stop the model from behaving like this.
            unlabeled_batch['hidden_states'] = denoised['prediction'].detach()

        unlabeled_noisy_view, _ = self._generate_noisy_view(
            unlabeled_batch['hidden_states'], 
            self.config.sigma * self.config.strong_factor, 
            self.config.mask_prob * self.config.strong_factor)
        s_logits = self.attacker_model.forward(
            unlabeled_noisy_view,
            attention_mask = unlabeled_batch['attention_mask'],
            denoise = False
        ).logits    # (B, L, V)

        if compute_loss:
            with torch.no_grad():
                weak_unlabeled_noisy_view, _ = self._generate_noisy_view(unlabeled_batch['hidden_states'])
                # weak_unlabeled_noisy_view = unlabeled_batch['hidden_states']
                t_logits = self.teacher_attacker_model.forward(
                    weak_unlabeled_noisy_view,
                    attention_mask = unlabeled_batch['attention_mask'],
                    denoise = False
                ).logits    # (B, L, V)
                
                # t_logits = self.teacher_attacker_model.forward(
                #     unlabeled_batch['hidden_states'],
                #     attention_mask = unlabeled_batch['attention_mask'],
                #     denoise = False
                # ).logits    # (B, L, V)

                t_logits_topk, t_idx_topk = torch.topk(t_logits, k=500, dim=-1) # (B, L, k)
                # lm_scores = self.score_model.score(t_idx_topk)  # (B, L, K)

                # score_weight = self.get_scheduled_score_weight(self.global_unsupervised_step)
                # fused = (1 - score_weight) * (t_logits_topk / self.config.temperature) \
                #     + score_weight * (lm_scores / self.config.temperature)
                fused = t_logits_topk / self.config.temperature
                q = torch.softmax(fused, dim=-1)    # (B, L, K)

                target = torch.full_like(t_logits, fill_value=1e-9)
                target.scatter_(2, t_idx_topk, q)   # (B, L, V)
                target = target.detach()

            s_log_probs = torch.log_softmax(s_logits / self.config.temperature, dim=-1) # (B, L, V)
            # s_log_probs_topk = s_log_probs.gather(2, t_idx_topk)  # (B, L, k)

            # consistency loss (KL). Multiply with T^2 to follow Hinton et al. "Distilling the Knowledge in a Neural Network",
            loss_consistency = F.kl_div(
                s_log_probs.view(-1, s_log_probs.size(-1)), 
                target.view(-1, target.size(-1)), 
                reduction='batchmean'
            ) * (self.config.temperature ** 2)

            loss = loss_consistency

            # if self.global_step > len(self.labeled_train_dataloaders[0]) * 10:
            #     # entropy loss, proposed in "Semi-Supervised Learning by Entropy Minimization" (NIPS 2005) by Yves Grandvalet, Yoshua Bengio.
            #     s_logits_clean = self.attacker_model.forward(
            #         unlabeled_batch['hidden_states'], 
            #         attention_mask=unlabeled_batch['attention_mask'],
            #         denoise=False
            #     ).logits
            #     s_p_clean = F.softmax(s_logits_clean / self.config.temperature, dim=-1)   # [B, L, V]
            #     s_logp_clean = torch.log(s_p_clean)
            #     loss_entropy = -(s_p_clean * s_logp_clean).sum(-1).mean()
            #     loss += 0.1 * loss_entropy

            return {'loss': loss,
                    'logits': s_logits}
        else:
            return {'logits': s_logits}

    def train_unsupervised(self):
        pro_bar = tqdm(range(len(self.unlabeled_train_dataloader)), disable=not self.manager.is_main_process)
        self.attacker_model.train()
        self.optimizer.zero_grad()
        total_loss_unsupervised = 0
        for step, unlabeled_batch in enumerate(self.unlabeled_train_dataloader):
            with self.manager.accumulate(self.attacker_model):
                outputs = self.forward_unsupervised(unlabeled_batch)

                loss = outputs['loss']
                s_logits = outputs['logits']
                
                self.manager.backward(loss)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                # EMA update teacher
                if step % self.config.sync_delay == 0:
                    with torch.no_grad():
                        for pt, ps in zip(self.teacher_attacker_model.parameters(), self.attacker_model.parameters()):
                            pt.data.mul_(self.config.alpha).add_(ps.data, alpha=1-self.config.alpha)

                pro_bar.update(1)
                pro_bar.set_description('[loss: {:.4f}]'.format(loss.item()))

                total_loss_unsupervised += loss.detach().float()
                self.manager.log(
                    {
                        "train/omnimatcher-loss-unsupervised": total_loss_unsupervised/(step+1),
                        "train/omnimatcher-lr": self.lr_scheduler.get_last_lr()[0],
                    },
                    step=self.global_step + step,
                )

                if step % self.config.compute_metric_every == 0:
                    preds = torch.topk(s_logits.detach(), k=self.max_k).indices
                    self.update_metric(unlabeled_batch, preds)
                    metric = self.finalize_metric(self.manager)
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric['train/A-' + k] = v
                    self.manager.log(metric, self.global_step + step)
            self.global_unsupervised_step += 1
        self.global_step += step

    def get_joint_unsup_weight(self, step):
        # return 0.2
        return step / self.total_steps

    def train_joint(self, epoch_id):
        shadow_idx = epoch_id % self.config.n_shadows
        pro_bar = tqdm(range(len(self.labeled_train_dataloaders[shadow_idx])), disable=not self.manager.is_main_process)
        self.attacker_model.train()
        self.optimizer.zero_grad()
        total_loss = 0
        total_loss_supervised = 0
        total_loss_unsupervised = 0
        for step, labeled_batch in enumerate(self.labeled_train_dataloaders[shadow_idx]):
            unlabeled_batch = next(self.unlabeled_train_dataloader_infinite)
            with self.manager.accumulate(self.attacker_model):
                sup_outputs = self.forward_supervised(shadow_idx, labeled_batch)
                unsup_outputs = self.forward_unsupervised(unlabeled_batch)

                loss_supervised = sup_outputs['loss']
                loss_unsupervised = unsup_outputs['loss']
                unsup_weight = self.get_joint_unsup_weight(self.global_step + step)
                loss = loss_supervised + unsup_weight * loss_unsupervised

                self.manager.backward(loss)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                # EMA update teacher
                if step % self.config.sync_delay == 0:
                    with torch.no_grad():
                        for pt, ps in zip(self.teacher_attacker_model.parameters(), self.attacker_model.parameters()):
                            pt.data.mul_(self.config.alpha).add_(ps.data, alpha=1-self.config.alpha)

                pro_bar.update(1)
                pro_bar.set_description('[loss: {:.4f}]'.format(loss.item()))

                total_loss += loss.detach().float()
                total_loss_supervised += loss_supervised.detach().float()
                total_loss_unsupervised += loss_unsupervised.detach().float()
                self.manager.log(
                    {
                        "train/omnimatcher-loss": total_loss/(step+1),
                        "train/omnimatcher-loss-supervised": total_loss_supervised/(step+1),
                        "train/omnimatcher-loss-unsupervised": total_loss_unsupervised/(step+1),
                        "train/omnimatcher-lr": self.lr_scheduler.get_last_lr()[0],
                    },
                    step=self.global_step + step,
                )

                if step % self.config.compute_metric_every == 0:
                    preds = torch.topk(sup_outputs['logits'].detach(), k=self.max_k).indices
                    self.update_metric(labeled_batch, preds)
                    metric = self.finalize_metric(self.manager)
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric['train/B-' + k] = v
                    self.manager.log(metric, self.global_step + step)

                    preds = torch.topk(unsup_outputs['logits'].detach(), k=self.max_k).indices
                    self.update_metric(unlabeled_batch, preds)
                    metric = self.finalize_metric(self.manager)
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric['train/A-' + k] = v
                    self.manager.log(metric, self.global_step + step)
        self.global_step += step

    def train_mixed(self, epoch_id, sup_ratio):
        logger.info(f"Epoch {epoch_id}: supervised ratio ({sup_ratio})")
        # epoch_len = len(self.labeled_train_dataloaders[0])
        epoch_len = self.strategy.epoch_len
        pro_bar = tqdm(range(epoch_len), disable=not self.manager.is_main_process)
        self.attacker_model.train()
        self.optimizer.zero_grad()
        total_loss_supervised = 0
        total_loss_unsupervised = 0
        total_loss_sup_atk = 0
        total_loss_denoise = 0
        supervised_steps = int(epoch_len * sup_ratio)
        step = 0
        logger.info(f"Epoch {epoch_id}: supervised training for {supervised_steps} steps")
        while step < supervised_steps:
            labeled_batch = next(self.labeled_train_dataloader_infinite)
            shadow_idx = labeled_batch.pop('shadow_idx')
            with self.manager.accumulate(self.attacker_model):
                sup_outputs = self.forward_supervised(shadow_idx, labeled_batch)

                loss_supervised = sup_outputs['loss']
                loss = loss_supervised

                self.manager.backward(loss)
                torch.nn.utils.clip_grad_norm_(self.attacker_model.parameters(), 0.5)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                # EMA update teacher
                if step % self.config.sync_delay == 0:
                    with torch.no_grad():
                        for pt, ps in zip(self.teacher_attacker_model.parameters(), self.attacker_model.parameters()):
                            pt.data.mul_(self.config.alpha).add_(ps.data, alpha=1-self.config.alpha)

                pro_bar.update(1)
                pro_bar.set_description('[loss: {:.4f}]'.format(loss.item()))

                total_loss_supervised += loss_supervised.detach().float()
                total_loss_sup_atk += sup_outputs['atk_loss'].detach().float()
                total_loss_denoise += sup_outputs['denoise_loss'].detach().float()
                self.manager.log(
                    {
                        "train/omnimatcher-loss-supervised": total_loss_supervised/(step+1),
                        "train/omnimatcher-loss-attack": total_loss_sup_atk/(step+1),
                        "train/omnimatcher-loss-denoise": total_loss_denoise/(step+1),
                        "train/omnimatcher-lr": self.lr_scheduler.get_last_lr()[0],
                    },
                    step=self.global_step + step,
                )

                if step % self.config.compute_metric_every == 0:
                    preds = torch.topk(sup_outputs['logits'].detach(), k=self.max_k).indices
                    self.update_metric(labeled_batch, preds)
                    metric = self.finalize_metric(self.manager)
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric['train/B-' + k] = v
                    self.manager.log(metric, self.global_step + step)
            step += 1

        logger.info(f"Epoch {epoch_id}: unsupervised training for {epoch_len - supervised_steps} steps")
        while step < epoch_len:
            unlabeled_batch = next(self.unlabeled_train_dataloader_infinite)
            with self.manager.accumulate(self.attacker_model):
                outputs = self.forward_unsupervised(unlabeled_batch)

                loss = outputs['loss']
                s_logits = outputs['logits']
                
                self.manager.backward(loss)
                torch.nn.utils.clip_grad_norm_(self.attacker_model.parameters(), 0.5)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                # EMA update teacher
                if step % self.config.sync_delay == 0:
                    with torch.no_grad():
                        for pt, ps in zip(self.teacher_attacker_model.parameters(), self.attacker_model.parameters()):
                            pt.data.mul_(self.config.alpha).add_(ps.data, alpha=1-self.config.alpha)

                pro_bar.update(1)
                pro_bar.set_description('[loss: {:.4f}]'.format(loss.item()))

                total_loss_unsupervised += loss.detach().float()
                self.manager.log(
                    {
                        "train/omnimatcher-loss-unsupervised": total_loss_unsupervised/(step + 1 - supervised_steps),
                        "train/omnimatcher-lr": self.lr_scheduler.get_last_lr()[0],
                    },
                    step=self.global_step + step,
                )

                if step % self.config.compute_metric_every == 0:
                    preds = torch.topk(s_logits.detach(), k=self.max_k).indices
                    self.update_metric(unlabeled_batch, preds)
                    metric = self.finalize_metric(self.manager)
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric['train/A-' + k] = v
                    self.manager.log(metric, self.global_step + step)

            step += 1

        self.global_step += epoch_len

    def train_finetune(self, epoch_id):
        epoch_len = self.strategy.epoch_len
        pro_bar = tqdm(range(epoch_len), disable=not self.manager.is_main_process)
        self.attacker_model.train()
        self.optimizer.zero_grad()
        total_loss_unsupervised = 0
        step = 0
        while step < epoch_len:
            for unlabeled_batch in self.eval_dataloader:
                with self.manager.accumulate(self.attacker_model):
                    outputs = self.forward_unsupervised(unlabeled_batch)

                    loss = outputs['loss']
                    s_logits = outputs['logits']
                    
                    self.manager.backward(loss)
                    torch.nn.utils.clip_grad_norm_(self.attacker_model.parameters(), 0.5)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                    # EMA update teacher
                    if step % self.config.sync_delay == 0:
                        with torch.no_grad():
                            for pt, ps in zip(self.teacher_attacker_model.parameters(), self.attacker_model.parameters()):
                                pt.data.mul_(self.config.alpha).add_(ps.data, alpha=1-self.config.alpha)

                    pro_bar.update(1)
                    pro_bar.set_description('[loss: {:.4f}]'.format(loss.item()))

                    total_loss_unsupervised += loss.detach().float()
                    self.manager.log(
                        {
                            "train/omnimatcher-loss-unsupervised": total_loss_unsupervised/(step + 1),
                            "train/omnimatcher-lr": self.lr_scheduler.get_last_lr()[0],
                        },
                        step=self.global_step + step,
                    )

                    if step % self.config.compute_metric_every == 0:
                        preds = torch.topk(s_logits.detach(), k=self.max_k).indices
                        self.update_metric(unlabeled_batch, preds)
                        metric = self.finalize_metric(self.manager)
                        for k in list(metric.keys()):
                            v = metric.pop(k)
                            metric['train/A-' + k] = v
                        self.manager.log(metric, self.global_step + step)
                step += 1

        self.global_step += epoch_len
    
    @torch.no_grad
    def eval(self, epoch_id=0, log=True):
        self.attacker_model.eval()
        pro_bar = tqdm(range(len(self.eval_dataloader)), disable=not self.manager.is_main_process)
        for batch in self.eval_dataloader:
            batch['hidden_states'], _ = self.real_defense.defend(batch)[:2]
            batch['sanitized_input_ids'] = batch['input_ids']
            batch['input_ids'] = batch['original_input_ids']
            self.eval_attack_sentences(batch, batch['hidden_states'])
            pro_bar.update(1)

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
        outputs = self.attacker_model.forward(perturbed, attention_mask=attention_mask, denoise=(self.config.denoise is not None))
        preds = torch.topk(outputs.logits, k=self.max_k).indices
        return preds
    
    def save(self, branch='omnimatcher'):
        """
        Save model, tokenizer, and permutation to a preconfigured directory in the global project manager.
        """
        # Also save tokenizer so that it is convenient to use AutoTokenizer to load from the path
        self.manager.save_model(self.attacker_model, branch=branch)
        self.manager.save_json(vars(self.config), 'omnimatcher_config.json', branch=branch)

    def load(self, model_name='omnimatcher', branch='omnimatcher'):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        """
        if self.config is None:
            self.config = OmniMatcherConfig(**self.manager.load_json('omnimatcher_config.json', branch=branch))

        set_denoiser_type(self.config.denoise)
        if model_name == 'invbert':
            self.attacker_model = InvBert().load().attacker_model
        elif model_name == 'omnimatcher':
            self.attacker_model = self.manager.load_model(
                InversionLM.get_concrete_model(self.config.attacker_model_name), branch=branch
            )
        else:
            self.attacker_model = InversionLM.get_concrete_model(model_name).from_pretrained(model_name)

        self.teacher_attacker_model = copy.deepcopy(self.attacker_model).eval()
        self.teacher_attacker_model.freeze()

        if self.config.beam_size > 0:
            self.beam = Beam(self.config.attacker_model_name, self.config.beam_size, self.config.candidate_size)
        
        return self
        


