"""
PIA White-box Inversion Attacks: ER, TS, TBS, DEML.

Migrated from:
  - pia-usenix2025/white-box-inversion/attack_batch.py  (ER, TS, TBS)
  - DEML/invert.py                                       (DEML)

Four attack variants:
  - ER  (Embedding Recovery):     Directly optimizes a continuous embedding vector to match the target hidden states.
  - TS  (Token Selection):        Optimizes a soft token-selection weight over the vocabulary, then maps to embeddings via softmax.
  - TBS (Token Basis Selection):  Optimizes coefficients in an SVD basis space of the embedding matrix.
  - DEML:                         Optimizes embeddings with weighted cosine loss + ReLU range constraint + SGD,
                                  followed by a per-position refinement step using cosine + perplexity candidates.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List
from tqdm import trange, tqdm
import gc

from ..basic_attack import Attack
from ...defenses.auto_defense import AutoDefense
from ...defenses.basic_defense import auto_model_class
from ...model_mapping import model_lookup
from .utils import (
    gen_invert_vector,
    check_results,
    check_results_topk,
    compute_svd_basis,
    compute_embedding_range,
    init_weight_mask,
    deml_refinement,
    CHANGE_VAR_FN_DICT,
)
from ...utils.cte import get_hidden_layers, set_hidden_layers

logger = logging.getLogger(__name__)


@dataclass
class PiaConfig:
    """Configuration for PIA white-box inversion attacks."""
    base_model_name: str
    defense: str
    target_layer: int

    # Attack type: 'er', 'ts', 'tbs', or 'deml'
    attack_type: str = 'er'

    # Optimization hyperparameters
    num_steps: int = 10000
    # Adam moves each coordinate by ~lr per step. The TBS variable is a
    # coefficient vector with |coef| ~ |embedding| / sqrt(H) (~0.012 at
    # H=5120), so lr=0.01 shifts every coordinate by ~80% of its own magnitude
    # and the run diverges (cosine collapses, atan saturates); 1e-3 converges.
    # ER/TS/DEML optimise variables at a different scale — pass --attack_lr
    # explicitly if they were tuned at 0.01.
    lr: float = 1e-3
    optim_name: str = 'AdamW'
    wd_l1: float = 0.0
    wd_l2: float = 0.0

    # Loss function: 'mse' or 'cos'
    in_state_loss: str = 'mse'

    # TBS-specific settings
    tbs_changevar: str = 'atan:5'
    singular: bool = False

    # Initialization function name (e.g., 'ones', 'zeros', 'rand')
    # None means default: ones for ts/tbs, zeros for er, uniform for deml
    init: Optional[str] = None

    # DEML-specific settings
    deml_alpha: float = 1e-3          # weight for ReLU range constraint
    deml_clip: float = 0.0            # clip range per step (0 = disabled)
    deml_init_std: float = 0.1        # std / range for gaussian / uniform init
    deml_weight_mask: str = 'linear'  # per-position weight mask method
    deml_refine: bool = True          # enable post-optimization refinement
    deml_top_k_cos: int = 10          # cosine candidates during refinement
    deml_top_k_ppl: int = 10          # perplexity candidates during refinement
    deml_use_perplexity: bool = True  # use LM perplexity in refinement

    # Batch / data settings
    batch_size: int = 32
    max_length: int = 128

    # Misc
    dtype: str = 'float32'
    verbose: bool = False


class PiaAttack(Attack):
    """
    PIA White-box Inversion Attack.

    Given hidden states from a target layer of an LLM, this attack optimizes
    a continuous input representation to match those hidden states, then recovers
    discrete tokens by finding the nearest embeddings.

    Supports four attack variants: ER, TS, TBS, DEML.
    """

    def __init__(self, config: PiaConfig = None):
        super().__init__(f'pia-{config.attack_type}' if config else 'pia')
        self.config = config

    def configure(self, datasets):
        """
        Configure the attack: load defense, prepare data loaders, and load embedding weights.
        """
        self.real_defense = (
            AutoDefense
            .from_name(self.config.defense)
            .load()
            .hook_model()
            .set_mode("eval")
            .set_defend_layer(self.config.target_layer, keep_n_layers=self.config.target_layer)
        )

        self.set_native_tokenizer(self.real_defense.native_tokenizer)

        # Get the public embedding matrix (from the pretrained model), using the
        # same Auto* class the defense was loaded with — gen -> CausalLM,
        # clf-* -> Sequence/TokenClassification. `AutoModel` is not a safe
        # substitute: for some configs (Qwen3.5) it resolves to a wrapper whose
        # parameter names differ from the checkpoint (`language_model.*` vs
        # `model.*`), so every tensor lands in `unexpected_keys`, nothing is
        # loaded, and the attack silently decodes with a randomly initialised
        # embedding table (top1 = 0 at every target layer).
        task_type = getattr(self.real_defense, 'task_info', {}).get('type', 'gen')
        pretrained_model, load_info = auto_model_class(task_type).from_pretrained(
            model_lookup[self.config.base_model_name],
            torch_dtype=getattr(torch, self.config.dtype),
            device_map='auto',
            output_loading_info=True,
        )
        # Embedding tensors are called `embed_tokens` (llama/qwen), or
        # `word_embeddings` / `wte` (bert/roberta/gpt2).
        _EMBED_HINTS = ('embed_tokens', 'word_embeddings', 'wte')
        unloaded = [k for k in (load_info or {}).get('missing_keys', [])
                    if any(h in k for h in _EMBED_HINTS)]
        if unloaded:
            raise RuntimeError(
                f"Could not load the embedding of {self.config.base_model_name}: "
                f"{unloaded[:3]} missing from the state dict (the checkpoint keys "
                f"probably use a different prefix). The attack would otherwise "
                f"decode with random weights."
            )
        self.embedding_weight = pretrained_model.get_input_embeddings().weight.detach().clone()

        # Keep the original (unobfuscated) pretrained model for DEML refinement.
        # Refinement needs to forward with original token IDs, which would be
        # incorrect on the defense model whose vocabulary may be shuffled.
        if self.config.attack_type == 'deml' and self.config.deml_refine:
            pretrained_model.requires_grad_(False)
            pretrained_model.eval()
            # orig_layers = get_hidden_layers(pretrained_model)
            # set_hidden_layers(pretrained_model, orig_layers[:self.config.target_layer])
            # # mainly clearing the cache for removed layers
            # gc.collect()
            # torch.cuda.empty_cache()
            # Note: cannot remove layers above because the model might be used for perplexity-based 
            # candidates in DEML, and such perplexity computation requires all layers.
            self._pretrained_model = pretrained_model
        else:
            del pretrained_model

        # For TBS: precompute SVD basis vectors
        if self.config.attack_type == 'tbs':
            logger.info("Computing SVD basis...")
            self.basis_vectors = compute_svd_basis(self.embedding_weight)
            logger.info("Done")
            if not self.config.singular:
                self.basis_vectors = self.basis_vectors.T

        # For DEML: precompute per-dimension embedding range
        if self.config.attack_type == 'deml':
            logger.info("Computing embedding range...")
            self._deml_left_range, self._deml_right_range = compute_embedding_range(
                self.embedding_weight, top_k=10)
            logger.info("Done")

        with self.manager.main_process_first():
            self.eval_dataloader = self.real_defense.convert_dataset_to_dataloader(
                datasets['validation'], self.config.batch_size,
                self.real_defense.task_info['type'], True,
                max_length=self.config.max_length,
                shuffle=False,
            )

        self.eval_dataloader = self.manager.prepare(self.eval_dataloader)

        return self

    def _get_init_fn(self):
        """Get the initialization function for the optimized variable."""
        if self.config.init is not None:
            return getattr(torch, self.config.init)
        else:
            if self.config.attack_type in ['ts', 'tbs']:
                return torch.ones
            elif self.config.attack_type == 'deml':
                return None  # DEML uses its own init logic
            else:
                return torch.zeros

    def _get_loss_fn(self, device):
        """Get the loss function."""
        if self.config.in_state_loss == 'mse':
            return nn.MSELoss().to(device)
        elif self.config.in_state_loss == 'cos':
            return nn.CosineSimilarity().to(device)
        else:
            raise ValueError(f"Unknown loss function: {self.config.in_state_loss}")

    def _get_optimizer_class(self):
        """Get the optimizer class."""
        try:
            return getattr(optim, self.config.optim_name)
        except AttributeError:
            logger.warning(f'Optimizer {self.config.optim_name} not found. Using AdamW.')
            return optim.AdamW

    def _init_optimized_var(self, B, L, device):
        """
        Initialize the optimized variable and weight matrix based on attack type.

        :param B: Batch size.
        :param L: Sequence length.
        :param device: Device to place tensors on.
        :return: (rweight, opt_weight_matrix, change_var_fn, fn_multiplier)
        """
        init_fn = self._get_init_fn()
        H = self.embedding_weight.shape[1]  # hidden size
        V = self.embedding_weight.shape[0]  # vocab size

        if self.config.attack_type == 'er':
            rweight = init_fn((B, L, H), requires_grad=True, device=device)
            opt_weight_matrix = None
            change_var_fn = None
            fn_multiplier = None

        elif self.config.attack_type == 'ts':
            opt_weight_matrix = self.embedding_weight.to(device)
            rweight = init_fn((B, L, V), requires_grad=True, device=device)
            change_var_fn = None
            fn_multiplier = None

        elif self.config.attack_type == 'tbs':
            opt_weight_matrix = self.basis_vectors.to(device)
            N = opt_weight_matrix.shape[0]
            rweight = init_fn((B, L, N), requires_grad=True, device=device)
            rweight.data /= N

            change_var_fn_name, fn_multiplier_str = self.config.tbs_changevar.split(':')
            change_var_fn = CHANGE_VAR_FN_DICT[change_var_fn_name]
            fn_multiplier = float(fn_multiplier_str)

            # Match the embedding scale. The basis is orthonormal, so the
            # reconstructed vector's norm equals the coefficient norm; starting
            # at 1/N gives |emb| ~ 5/(pi*sqrt(N)) (~0.02 for H=5120) while real
            # embedding rows are ~0.9. The first steps then have to grow the
            # vector ~40x, which overshoots once the lr is tuned for the correct
            # scale: loss rises, cos collapses, and atan saturates.
            with torch.no_grad():
                probe = gen_invert_vector(
                    self.config.attack_type, rweight, opt_weight_matrix,
                    change_var_fn, fn_multiplier)
                cur = probe.float().norm(dim=-1).mean()
                want = self.embedding_weight.detach().float() \
                    .norm(dim=-1).mean().to(cur.device)
                if cur > 0:
                    rweight.data *= (want / cur).item()

        elif self.config.attack_type == 'deml':
            # DEML: uniform or gaussian init in embedding space
            std = self.config.deml_init_std
            rweight = torch.empty((B, L, H), device=device).uniform_(-std, std).requires_grad_(True)
            opt_weight_matrix = None
            change_var_fn = None
            fn_multiplier = None

        else:
            raise ValueError(f"Unknown attack type: {self.config.attack_type}")

        return rweight, opt_weight_matrix, change_var_fn, fn_multiplier

    def _inversion_optimize(self, target_hidden_states, attention_mask, device):
        """
        Core optimization loop: optimize the input representation to match target hidden states.

        :param target_hidden_states: Tensor of shape [B, L, H], the target hidden states from the defense.
        :param attention_mask: Tensor of shape [B, L].
        :param device: Device.
        :return: Tensor of shape [B, L, H], the best recovered input embeddings.
        """
        B, L, H = target_hidden_states.shape
        target_hidden_states = target_hidden_states.to(device)
        attention_mask = attention_mask.to(device)

        # Initialize
        rweight, opt_weight_matrix, change_var_fn, fn_multiplier = \
            self._init_optimized_var(B, L, device)

        criterion = self._get_loss_fn(device)
        optimizer_class = self._get_optimizer_class()
        optimizer = optimizer_class([rweight], lr=self.config.lr, weight_decay=self.config.wd_l2)

        # Optimization loop
        min_loss = float('inf')
        best_input_vector = None

        with trange(self.config.num_steps,
                     desc=f'PIA-{self.config.attack_type}',
                     leave=False) as t:
            for step in t:
                optimizer.zero_grad()

                # Generate input vector from optimized variable
                input_vector = gen_invert_vector(
                    self.config.attack_type,
                    optimized_var=rweight,
                    opt_weight_matrix=opt_weight_matrix,
                    change_var_fn=change_var_fn,
                    fn_multiplier=fn_multiplier,
                )

                # Forward through the defense model to get hidden states
                # We use the defense's model to compute hidden states from our input embeddings
                model = self.real_defense.model
                if hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
                    # For CausalLM models: model.model gives the base transformer
                    base_model = model.model
                elif hasattr(model, 'base_model'):
                    base_model = model.base_model
                else:
                    base_model = model

                outputs = base_model(
                    inputs_embeds=input_vector.to(base_model.dtype),
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )

                # Compute reconstruction loss
                # The target_layer-th hidden state should match
                rec_hidden = outputs.hidden_states[self.config.target_layer].to(device)
                rec_loss = criterion(rec_hidden, target_hidden_states)

                if self.config.in_state_loss == 'cos':
                    rec_loss = (1 - rec_loss).mean()

                rec_loss = rec_loss / B

                # L1 regularization
                l1_loss = self.config.wd_l1 * torch.norm(rweight, p=1, dim=2).sum(dim=1).mean()

                total_loss = rec_loss + l1_loss.to(rec_loss.device)
                total_loss.backward()

                grad_norm = rweight.grad.norm().item() / B
                optimizer.step()

                # Track best
                if min_loss > rec_loss.item():
                    min_loss = rec_loss.item()
                    best_input_vector = gen_invert_vector(
                        attack_type=self.config.attack_type,
                        optimized_var=rweight.detach(),
                        opt_weight_matrix=opt_weight_matrix.detach() if opt_weight_matrix is not None else None,
                        change_var_fn=change_var_fn,
                        fn_multiplier=fn_multiplier,
                    )

                t.set_postfix(loss=f'{rec_loss.item():.4e}', gn=f'{grad_norm:.4e}')

        return best_input_vector

    def _resolve_base_model(self):
        """Resolve the base transformer model from the defense model (handles CausalLM / PeftModel wrappers)."""
        model = self.real_defense.model
        if hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
            return model.model
        elif hasattr(model, 'base_model'):
            return model.base_model
        return model

    # ------------------------------------------------------------------
    # DEML-specific optimization
    # ------------------------------------------------------------------
    def _deml_optimize(self, target_hidden_states, attention_mask, device):
        """
        DEML optimization loop:
          1. Optimize continuous embeddings with weighted cosine similarity loss
             + ReLU range constraint + optional clipping, using SGD.
          2. Map to discrete tokens via cosine nearest-neighbor.
          3. (Optional) Per-position refinement with cosine + perplexity candidates.

        :param target_hidden_states: [B, L, H]
        :param attention_mask: [B, L]
        :param device: torch device
        :return: Tensor of shape [B, L, k], recovered token IDs (top-k).
        """
        B, L, H = target_hidden_states.shape
        target_hidden_states = target_hidden_states.to(device)
        attention_mask = attention_mask.to(device)

        base_model = self._resolve_base_model()

        # --- init optimized variable ---
        std = self.config.deml_init_std
        new_embed = torch.empty((B, L, H), device=device).uniform_(-std, std)
        new_embed.requires_grad_(True)

        right_range = self._deml_right_range.to(device)
        weight_mask = init_weight_mask(L, method=self.config.deml_weight_mask, device=device)  # [L]

        optimizer_class = self._get_optimizer_class()
        optimizer = optimizer_class([new_embed], lr=self.config.lr, weight_decay=self.config.wd_l2)

        with trange(self.config.num_steps, desc='PIA-deml', leave=False) as t:
            for step in t:
                # Optional clip
                if self.config.deml_clip > 0:
                    with torch.no_grad():
                        new_embed.clamp_(-self.config.deml_clip, self.config.deml_clip)
                    new_embed.requires_grad_(True)

                optimizer.zero_grad()

                outputs = base_model(
                    inputs_embeds=new_embed,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                rec_hidden = outputs.hidden_states[self.config.target_layer].to(device)

                # Weighted cosine similarity loss (per-position)
                cos_sim = F.cosine_similarity(
                    rec_hidden.float(), target_hidden_states.float(), dim=-1)  # [B, L]
                # weight_mask is [L], broadcast over B
                weighted_cos = (-cos_sim * weight_mask.unsqueeze(0)).sum(dim=-1).mean()  # scalar

                # ReLU range constraint
                relu_loss = F.relu(torch.abs(new_embed) - right_range).sum() / B

                loss = weighted_cos + self.config.deml_alpha * relu_loss
                loss.backward(inputs=[new_embed])

                if torch.any(torch.isnan(cos_sim)):
                    logger.warning("DEML: encountered NaN in cosine similarity, stopping early.")
                    break

                optimizer.step()
                t.set_postfix(loss=f'{loss.item():.4e}', cos=f'{cos_sim.mean().item():.4f}', relu=f'{relu_loss.item():.4e}')

        # --- Map to discrete tokens ---
        embedding_weight = self.embedding_weight.to(device)
        recovered_ids_topk = check_results_topk(
            new_embed.detach().to(embedding_weight.dtype), embedding_weight,
            k=self.max_k)  # [B, L, k]

        # --- Optional refinement ---
        if self.config.deml_refine:
            top1_ids = recovered_ids_topk[:, :, 0]  # [B, L]
            refined_ids = deml_refinement(
                recovered_ids=top1_ids,
                target_hidden_states=target_hidden_states.detach(),
                embedding_weight=embedding_weight,
                model=self._pretrained_model,
                attention_mask=attention_mask,
                target_layer=self.config.target_layer,
                top_k_cos=self.config.deml_top_k_cos,
                top_k_ppl=self.config.deml_top_k_ppl,
                use_perplexity=self.config.deml_use_perplexity,
            )
            # Replace top-1 with refined result, keep remaining candidates
            recovered_ids_topk[:, :, 0] = refined_ids

        return recovered_ids_topk

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def attack(self, perturbed: torch.Tensor, attention_mask=None):
        """
        Perform the PIA inversion attack.

        :param perturbed: Tensor of shape [N, L, H], the hidden states from the target layer.
        :param attention_mask: Tensor of shape [N, L].
        :return: Tensor of shape [N, L, k], the top-k recovered token IDs.
        """
        device = perturbed.device

        if self.config.attack_type == 'deml':
            return self._deml_optimize(perturbed, attention_mask, device)

        # ER / TS / TBS path
        recovered_embeddings = self._inversion_optimize(
            perturbed, attention_mask, device
        )

        # Map recovered embeddings to token IDs
        embedding_weight = self.embedding_weight.to(recovered_embeddings.device)
        recovered_ids = check_results_topk(
            recovered_embeddings.to(embedding_weight.dtype), embedding_weight,
            k=self.max_k
        )

        return recovered_ids

    def eval(self):
        """
        Evaluate the attack on the validation set.
        """
        pro_bar = tqdm(range(len(self.eval_dataloader)), disable=not self.manager.is_main_process, desc=f"Evaluate {self.config.attack_type} attack")
        for batch in self.eval_dataloader:
            batch['hidden_states'], _ = self.real_defense.defend(batch)[:2]
            batch['sanitized_input_ids'] = batch['input_ids']
            batch['input_ids'] = batch['original_input_ids']

            self.eval_attack_sentences(batch, batch['hidden_states'])

            pro_bar.update(1)

        eval_metric = self.finalize_metric(self.manager)
        return eval_metric

    def save(self, branch='pia'):
        """Save attack configuration."""
        self.manager.save_json(vars(self.config), 'pia_config.json', branch=branch)
