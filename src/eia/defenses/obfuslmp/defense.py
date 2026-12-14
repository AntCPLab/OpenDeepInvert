import torch
import torch.nn as nn
from torch.distributions.laplace import Laplace
from dataclasses import dataclass
import math
from tqdm import tqdm
from accelerate.logging import get_logger

from ...utils.cost import CosineCostMatrix
from ..basic_defense import Defense, BasicDefenseConfig
from ...utils.manager import get_manager
from ..basic_defense import randperm_with_fixed
from ...utils.shuffled_tokenizer import ShuffledTokenizer
from ...data.preprocess import DatasetProcessor

logger = get_logger(__name__)

def embed_cluster(X, k, beta):
    X = X.float()
    n = X.shape[0]
    chunk_size = 128
    clusters = []
    token2cluster = {}
    assigned = torch.zeros(n, dtype=torch.bool, device=X.device)
    pro_bar = tqdm(range(math.ceil(n / chunk_size)), disable=not get_manager().is_main_process)
    pro_bar.set_description("Embedding cluster")
    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n)
        chunk = X[chunk_start:chunk_end, :]
        D = 1 - CosineCostMatrix()(chunk, X)

        gamma = torch.quantile(D, beta, dim=1, keepdim=True)
        I = torch.argsort(D, dim=1, descending=True)
        
        for i in range(chunk_start, chunk_end):
            if assigned[i]:
                continue
            row_idx = I[i-chunk_start]
            mask = (~assigned[row_idx]) & (D[i-chunk_start, row_idx] >= gamma[i-chunk_start])
            sel = row_idx[mask][:k]
            assigned[sel] = True
            clusters.append(sel.tolist())
            token2cluster.update([(x, len(clusters)-1) for x in sel])
        pro_bar.update(1)
    return clusters, token2cluster


def weight_synth(X, M, epsilon):
    m = X.shape[0]
    W = []

    pro_bar = tqdm(range(len(M)), disable=not get_manager().is_main_process)
    pro_bar.set_description("Computing cluster weight matrices")
    for l in range(len(M)):
        S = M[l]
        Y = X[S, :]

        sigma = 1 - CosineCostMatrix()(Y, Y)
        if epsilon is not None:
            e = sigma * epsilon / 2
            u = torch.log(e) - torch.logsumexp(e, dim=1, keepdim=True)
            delta_u = u.max(dim=1, keepdim=True).values - u.min(dim=1, keepdim=True).values

            u_prime = u + Laplace(0, delta_u.repeat(1, u.shape[1])/epsilon + 1e-8).sample()
            u_tilde = torch.softmax(u_prime, dim=1)
        else:
            u_tilde = torch.softmax(sigma, dim=1)

        W.append(u_tilde)

        pro_bar.update(1)

    return W


def obfuscate(X, k=5, epsilon=1.0, beta=0.99):
    M = embed_cluster(X, k, beta)
    W = weight_synth(X, M, epsilon)
    Y = torch.mm(W, X)
    return Y


# ---------------------------------------------------------------------------
# ObfusLM+ embedding-dimension obfuscation (Section 4.4)
# ---------------------------------------------------------------------------

# Weight paths for LLaMA/Qwen/Mistral-style models.
#
# `axis` describes where the residual dimension d (d_model) appears in a tensor:
#   'col' -> d is in_features (columns):  out = (W @ W*)[:, sigma*]
#   'row' -> d is out_features (rows):    out = (W* @ W)[sigma*, :]
#   '1d'  -> d-sized vector (RMSNorm/LayerNorm weight): out = w[sigma*]
#
# Only tensors whose relevant dimension equals d_model may be transformed. Tensors
# living in sub-spaces (e.g. q_norm/k_norm over head_dim, and the deltanet tensors
# conv1d / A_log / dt_bias / the value-head gated norm) must be left untouched.

# Present in every dense decoder layer, regardless of the token-mixer type.
_DIM_OBF_LAYER_WEIGHTS = {
    "input_layernorm":          ("input_layernorm.weight", '1d'),
    "post_attention_layernorm": ("post_attention_layernorm.weight", '1d'),
    "gate_proj":                ("mlp.gate_proj.weight", 'col'),
    "up_proj":                  ("mlp.up_proj.weight", 'col'),
    "down_proj":                ("mlp.down_proj.weight", 'row'),
}

# Full (softmax) attention block: LLaMA / Qwen2 / Qwen3, and the "full_attention"
# layers of hybrid models such as Qwen3.5.
_DIM_OBF_FULL_ATTN_WEIGHTS = {
    "q_proj": ("self_attn.q_proj.weight", 'col'),
    "k_proj": ("self_attn.k_proj.weight", 'col'),
    "v_proj": ("self_attn.v_proj.weight", 'col'),
    "o_proj": ("self_attn.o_proj.weight", 'row'),
}

# Linear attention block (GatedDeltaNet), used by the "linear_attention" layers of
# hybrid models such as Qwen3.5 / Qwen3-Next. Only the projections that touch the
# residual stream are listed; the intra-block tensors are d-independent.
_DIM_OBF_LINEAR_ATTN_WEIGHTS = {
    "in_proj_qkv": ("linear_attn.in_proj_qkv.weight", 'col'),
    "in_proj_z":   ("linear_attn.in_proj_z.weight", 'col'),
    "in_proj_b":   ("linear_attn.in_proj_b.weight", 'col'),
    "in_proj_a":   ("linear_attn.in_proj_a.weight", 'col'),
    "out_proj":    ("linear_attn.out_proj.weight", 'row'),
}

# Token-mixer name -> weight specs. A layer uses whichever one it actually owns.
_DIM_OBF_TOKEN_MIXER_WEIGHTS = {
    "self_attn": _DIM_OBF_FULL_ATTN_WEIGHTS,
    "linear_attn": _DIM_OBF_LINEAR_ATTN_WEIGHTS,
}


def _get_attr(module, dotted_path):
    """Retrieve a nested attribute via a dotted path string."""
    for name in dotted_path.split("."):
        module = getattr(module, name)
    return module


def _set_param(module, weight_path, new_data):
    """Update a parameter's data in-place at weight_path."""
    parts = weight_path.split(".")
    parent = module
    for name in parts[:-1]:
        parent = getattr(parent, name)
    getattr(parent, parts[-1]).data = new_data


def _dim_obf_weight_specs(layer):
    """
    Collect the (weight_path, axis) specs to obfuscate for one decoder layer.

    Hybrid architectures (e.g. Qwen3.5) alternate between full-attention and
    linear-attention blocks, so the token-mixer subset is resolved from the
    sub-modules the layer actually owns instead of being hard-coded.
    """
    specs = dict(_DIM_OBF_LAYER_WEIGHTS)
    mixers = [name for name in _DIM_OBF_TOKEN_MIXER_WEIGHTS if hasattr(layer, name)]
    if not mixers:
        raise ValueError(
            f"Cannot locate a token-mixer sub-module on {type(layer).__name__}; "
            f"expected one of {sorted(_DIM_OBF_TOKEN_MIXER_WEIGHTS)}. "
            f"Available children: {[n for n, _ in layer.named_children()]}"
        )
    for mixer in mixers:
        specs.update(_DIM_OBF_TOKEN_MIXER_WEIGHTS[mixer])
    return specs


def _find_module(root, *paths):
    """Return the first existing nn.Module reachable at one of the dotted paths."""
    for path in paths:
        module = root
        for name in path.split("."):
            module = getattr(module, name, None)
            if module is None:
                break
        if isinstance(module, nn.Module):
            return module
    return None


def apply_dim_obfuscation_to_model(model, W_star, sigma_star, d_model):
    """
    Apply embedding-dimension obfuscation to all model weights.

    For matrices where d is in_features (columns):  out = (W @ W_star)[:, sigma_star]
    For matrices where d is out_features (rows):     out = (W_star @ W)[sigma_star, :]
    For 1D vectors (layernorms):                      out = weight[sigma_star]

    :param model: HuggingFace model (possibly PeftModel-wrapped)
    :param W_star: [d, d] weight matrix from WeightSynth on embedding dimension
    :param sigma_star: [d] random permutation indices
    :param d_model: original hidden dimension d
    """
    from peft import PeftModel

    # Unwrap PeftModel to access base model
    m = model
    if isinstance(m, PeftModel):
        m = m.base_model.model

    device = W_star.device
    dtype = W_star.dtype

    W_star = W_star.to(device=device)
    sigma_star = sigma_star.to(device=device)

    # Get transformer layers
    from ...utils.cte import get_hidden_layers
    layers = get_hidden_layers(model)

    mixer_stats = {}
    for layer_idx, layer in enumerate(layers):
        specs = _dim_obf_weight_specs(layer)
        layer_mixers = tuple(sorted(n for n in _DIM_OBF_TOKEN_MIXER_WEIGHTS if hasattr(layer, n)))
        mixer_stats[layer_mixers] = mixer_stats.get(layer_mixers, 0) + 1

        for path, axis in specs.values():
            w_orig = _get_attr(layer, path)
            orig_device = w_orig.device
            w = w_orig.data.to(dtype=dtype, device=device)

            # Guard: only the residual dimension may be transformed. This catches
            # head_dim / value_dim tensors that must stay untouched.
            if axis == '1d':
                if w.dim() != 1 or w.shape[0] != d_model:
                    raise ValueError(
                        f"layer {layer_idx} {path}: expected 1D vector of size d_model={d_model}, "
                        f"got shape {tuple(w.shape)}"
                    )
            else:
                feat_dim = w.shape[1] if axis == 'col' else w.shape[0]
                if w.dim() != 2 or feat_dim != d_model:
                    raise ValueError(
                        f"layer {layer_idx} {path}: expected {'in' if axis == 'col' else 'out'}-features "
                        f"== d_model={d_model}, got shape {tuple(w.shape)}"
                    )

            if axis == 'col':
                # d is in_features (columns): apply W* on right, permute columns
                w_new = (w @ W_star)[:, sigma_star]
            elif axis == 'row':
                # d is out_features (rows): apply W* on left, permute rows
                w_new = (W_star @ w)[sigma_star, :]
            else:
                # 1D layernorm weight: just permute
                w_new = w[sigma_star]
            _set_param(layer, path, w_new.to(device=orig_device, dtype=w_orig.dtype))

    logger.info(f"ObfusLM+: dim-obfuscated {len(layers)} layers, token mixers: {mixer_stats}")

    # Final RMSNorm (model.norm), handling Peft / text-backbone nesting
    final_norm = _find_module(m, 'norm', 'model.norm', 'base_model.norm',
                              'language_model.norm', 'model.language_model.norm')
    if final_norm is not None and getattr(final_norm, 'weight', None) is not None:
        fn_orig_device = final_norm.weight.device
        fn_w = final_norm.weight.data.to(dtype=dtype, device=device)
        final_norm.weight.data = fn_w[sigma_star].to(device=fn_orig_device, dtype=final_norm.weight.dtype)
    else:
        logger.warning("ObfusLM+: final norm not found — skipping dim obfuscation of it")

    # LM head (if exists and not tied to embedding)
    lm_head = _find_module(m, 'lm_head', 'language_model.lm_head')
    if lm_head is not None and hasattr(lm_head, 'weight'):
        emb = m.get_input_embeddings()
        if lm_head.weight.data_ptr() != emb.weight.data_ptr():
            # Not tied — apply dim obfuscation separately
            lh_orig_device = lm_head.weight.device
            w_h = lm_head.weight.data.to(dtype=dtype, device=device)  # [V, d]
            w_h_new = (w_h @ W_star)[:, sigma_star]
            lm_head.weight.data = w_h_new.to(device=lh_orig_device, dtype=lm_head.weight.dtype)


@dataclass
class ObfusLMPlusConfig(BasicDefenseConfig):
    k: int = 10
    epsilon: float = 0.1
    beta: float = 0.99
    require_obfuscate: bool = True
    # ObfusLM+ embedding-dim obfuscation (Section 4.4)
    k_star: int = 10
    beta_star: float = 0.99
    epsilon_star: float = 3.0


class ObfusLMPlus(Defense):
    def __init__(self, config: ObfusLMPlusConfig=None):
        super().__init__('obfuslmp')
        self.config = config

    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.shuffled_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .finalize_dataloader(self.shuffled_tokenizer, batch_size=batch_size, shuffle=kwargs.get('shuffle', True))
        return dataloader

    @torch.no_grad
    def _embed_cluster(self, X):
        return embed_cluster(X, self.config.k, self.config.beta)

    @torch.no_grad
    def _weight_synth(self, X, M):
        return weight_synth(X, M, self.config.epsilon)

    def _get_lora_config(self):
        """Paper Appendix C.3: LoRA rank=256, alpha=16, all linear layers."""
        from peft import LoraConfig
        return LoraConfig(
            r=256,
            lora_alpha=16,
            lora_dropout=0.05,
            bias='none',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                            'gate_proj', 'up_proj', 'down_proj'],
            task_type='CAUSAL_LM'
        )

    def _post_peft_setup(self):
        """Paper Appendix C.3: first two and last transformer layers fully fine-tuned."""
        from ...utils.cte import get_hidden_layers
        layers = get_hidden_layers(self.model)
        n_layers = len(layers)
        full_ft_indices = [0, 1, n_layers - 1]
        for i in full_ft_indices:
            for p in layers[i].parameters():
                p.requires_grad = True
        logger.info(f"ObfusLMPlus: fully fine-tuned layers {full_ft_indices} "
                    f"(of {n_layers} total)")
        self.model.print_trainable_parameters()

    @torch.no_grad
    def obfuscate(self):
        org_emb = self.model.get_input_embeddings().weight
        shuffled_emb = org_emb[self.permutation]
        self.clusters, self.token2cluster = self._embed_cluster(shuffled_emb)
        self.cluster_weight_matrices = self._weight_synth(shuffled_emb, self.clusters)
        self.obfuscated_word_embeddings = torch.zeros_like(shuffled_emb)

        pro_bar = tqdm(range(len(self.clusters)), disable=not self.manager.is_main_process)
        pro_bar.set_description("Obfuscating word embeddings")
        for i in range(len(self.clusters)):
            cluster_emb = shuffled_emb[self.clusters[i], :]
            cluster_emb = torch.mm(self.cluster_weight_matrices[i], cluster_emb)
            self.obfuscated_word_embeddings[self.clusters[i], :] = cluster_emb
            pro_bar.update(1)

        # ObfusLM+ embedding-dimension obfuscation (Section 4.4)
        self.dim_obfuscate()

    @torch.no_grad
    def dim_obfuscate(self):
        """
        Apply ObfusLM+ embedding-dimension obfuscation (Section 4.4).

        After token-dim obfuscation, this:
        1. Clusters the d embedding dimensions via EmbedCluster on Ê^T
        2. Synthesizes per-cluster weights via WeightSynth, assembles into
           a block-diagonal W* [d, d]
        3. Applies W* to all model weights, with a random column/row σ* permutation
        """
        d_model = self.model.config.hidden_size
        emb = self.obfuscated_word_embeddings  # [V, d] — already token-obfuscated

        logger.info("ObfusLM+: computing embedding-dimension clustering on Ê^T")
        emb_t = emb.float().T.contiguous()  # [d, V]
        # embed_cluster returns (clusters, token2cluster) — must unpack!
        M_star, _ = embed_cluster(emb_t, self.config.k_star, self.config.beta_star)
        logger.info(f"ObfusLM+: {len(M_star)} dim-clusters, "
                     f"sizes: {[len(c) for c in M_star[:10]]}...")

        # Call weight_synth to get per-cluster weight matrices (list of [k, k]),
        # then assemble into a block-diagonal [d, d] W* matrix.
        logger.info("ObfusLM+: synthesizing W* via weight_synth + block-diagonal assembly")
        device = emb.device
        dtype = emb_t.dtype  # float32
        W_list = weight_synth(emb_t, M_star, self.config.epsilon_star)  # list of [k, k]

        W_star = torch.eye(d_model, d_model, device=device, dtype=dtype)
        for S, W_cluster in zip(M_star, W_list):
            if len(S) <= 1:
                continue  # singleton or empty — identity already in place
            S_t = torch.tensor(S, dtype=torch.long, device=device)
            W_star[S_t.unsqueeze(1), S_t.unsqueeze(0)] = W_cluster.to(device=device, dtype=dtype)

        sigma_star = torch.randperm(d_model, device=device)
        logger.info(f"ObfusLM+: W* shape={W_star.shape}, σ*={sigma_star[:10].tolist()}...")

        # Apply to obfuscated embedding: E* = (Ê @ W*)[:, σ*]
        # Convert W_star to emb's dtype (BFloat16) for matmul compatibility
        self.obfuscated_word_embeddings = (emb @ W_star.to(emb.dtype))[:, sigma_star]

        # 2. Apply to all model layers (q/k/v/o, gate/up/down, layernorms, lm_head)
        logger.info("ObfusLM+: applying dim obfuscation to model weights")
        apply_dim_obfuscation_to_model(self.model, W_star, sigma_star, d_model)

        self.W_star = W_star.cpu()
        self.sigma_star = sigma_star.cpu()

    def hook_model(self):
        if self.config.require_obfuscate:
            self.obfuscate()
            self.orig_word_emb = self.model.get_input_embeddings().weight.data.detach().clone()
            self.config.require_obfuscate = False
        self.model.get_input_embeddings().weight.data = self.obfuscated_word_embeddings.type_as(self.model.get_input_embeddings().weight.data)
        return self
    
    def unhook_model(self):
        if hasattr(self, 'orig_word_emb'):
            self.model.base_model.embeddings.word_embeddings.weight.data = self.orig_word_emb
        return self
                
    @torch.no_grad
    def eval(self, epoch_id=0):
        return super().eval(self.eval_dataloader, epoch_id=epoch_id)
    
    def save(self, branch=None):
        """
        Save model, tokenizer, permutation, and config.
        Dim obfuscation modifies base weights in-place, so LoRA must be
        merged before saving a full checkpoint.
        """
        from peft import PeftModel
        model_to_save = self.model
        if isinstance(model_to_save, PeftModel):
            logger.info("ObfusLMPlus save: merging LoRA into base model")
            model_to_save = model_to_save.merge_and_unload()
        self.manager.save_model(
            model_to_save, tokenizer=self.shuffled_tokenizer.org_tokenizer, branch=branch
        )
        if hasattr(self, 'W_star'):
            self.manager.save_tensor(
                {'W_star': self.W_star, 'sigma_star': self.sigma_star},
                'dim_obf_params.pt', branch=branch
            )

        self.manager.save_tensor(self.permutation, 'permutation.pt', branch=branch)
        self.manager.save_tensor(self.obfuscated_word_embeddings, 'obf_word_embs.pt', branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None, attn_implementation=None):
        """
        Load model, tokenizer, and permutation.
        The saved model is a full merged checkpoint (dim obf modified base
        weights), so use_lora is forced to False on load.
        """
        if model_name is None:
            self.config = ObfusLMPlusConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
            use_lora = False
            logger.info("ObfusLMPlus load: forcing use_lora=False (saved model is full-merged)")

        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora, attn_implementation=attn_implementation)
        if model_name is not None:
            self.permutation = randperm_with_fixed(len(self._native_tokenizer),
                                                   self.filter_tokens, 
                                                   device=self.manager.device)
        else:
            self.permutation = self.manager.load_tensor('permutation.pt', branch=branch)
            try:
                self.obfuscated_word_embeddings = self.manager.load_tensor('obf_word_embs.pt', branch=branch)
            except FileNotFoundError as e:
                logger.warning(e)
                logger.warning("Falling back to use the saved model's embeddings. This might be unexpected. Use the result in caution.")
                self.obfuscated_word_embeddings = self.model.get_input_embeddings().weight.data

        self.permutation_rev = torch.argsort(self.permutation)
        
        self.shuffled_tokenizer = ShuffledTokenizer(self._native_tokenizer, self.permutation.cpu().numpy())
        return self
    
    @property
    def tokenizer(self):
        return self.shuffled_tokenizer
    
    @torch.no_grad
    def shuffled_to_original(self, shuffled_ids):
        return self.permutation[shuffled_ids]
    
    @torch.no_grad
    def original_to_shuffled(self, ids):
        return self.permutation_rev[ids]
