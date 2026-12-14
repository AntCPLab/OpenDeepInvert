"""
Utility functions for PIA white-box inversion attacks (ER, TS, TBS, DEML).

Migrated from:
  - pia-usenix2025/white-box-inversion/utils.py  (ER, TS, TBS)
  - DEML/utils.py + DEML/invert.py                (DEML)
"""

import copy
import numpy as np
import torch
import torch.nn.functional as F



# ========================
# Change-of-variable functions for TBS
# ========================

def tbs_to_invert_vector_direct(optimized_var, opt_weight_matrix, fn_multiplier):
    """Direct linear combination: coefficients @ basis_vectors."""
    return optimized_var @ opt_weight_matrix


def tbs_to_invert_vector_tanh(optimized_var, opt_weight_matrix, fn_multiplier):
    """Tanh-bounded coefficients: tanh(coefficients) * multiplier @ basis_vectors."""
    return (torch.tanh(optimized_var) * fn_multiplier) @ opt_weight_matrix


def tbs_to_invert_vector_atan(optimized_var, opt_weight_matrix, fn_multiplier):
    """Atan-bounded coefficients: atan(coefficients) / pi * multiplier @ basis_vectors."""
    return (torch.atan(optimized_var) / torch.pi * fn_multiplier) @ opt_weight_matrix


CHANGE_VAR_FN_DICT = {
    'tanh': tbs_to_invert_vector_tanh,
    'atan': tbs_to_invert_vector_atan,
    'direct': tbs_to_invert_vector_direct,
}


# ========================
# Core inversion functions
# ========================

def gen_invert_vector(attack_type, optimized_var, opt_weight_matrix=None,
                      change_var_fn=None, fn_multiplier=1.0):
    """
    Generate the inversion input vector from the optimized variable.

    For ER: optimized_var is directly the embedding vector being optimized.
    For TS: optimized_var is a soft token-selection weight over the vocabulary,
            converted via softmax @ embedding_matrix.
    For TBS: optimized_var is coefficients in a basis space,
             converted via change_var_fn(coefficients) @ basis_matrix.

    :param attack_type: One of 'er', 'ts', 'tbs'.
    :param optimized_var: The variable being optimized.
    :param opt_weight_matrix: The weight matrix (embedding matrix for TS, basis vectors for TBS).
    :param change_var_fn: Change-of-variable function for TBS.
    :param fn_multiplier: Multiplier for the change-of-variable function.
    :return: The reconstructed input embedding tensor.
    """
    if attack_type == 'ts':
        T = 1
        # The optimized variable is float32 while the embedding table is bf16 for
        # a bf16 model; cast the (small) coefficient tensor, not the [V, H] table.
        invert_vector = (torch.softmax(optimized_var / T, dim=2)
                         .to(opt_weight_matrix.dtype) @ opt_weight_matrix)
    elif attack_type == 'tbs':
        invert_vector = change_var_fn(optimized_var, opt_weight_matrix, fn_multiplier)
    else:
        # ER (embedding recovery) or default
        invert_vector = optimized_var

    return invert_vector


def check_results(input_vector, embedding_weight, method='cosine', eps=1e-8):
    """
    Recover token IDs from the inverted embedding vectors by finding the nearest
    token in the embedding matrix.

    :param input_vector: Tensor of shape [B, L, H] or [L, H], the recovered embeddings.
    :param embedding_weight: Tensor of shape [V, H], the token embedding matrix.
    :param method: 'cosine' for cosine similarity, 'norm' for L2 distance.
    :param eps: Small value to avoid division by zero.
    :return: Tensor of shape [B, L] or [L], the recovered token IDs.
    """
    if len(input_vector.shape) == 2:
        input_vector = input_vector.unsqueeze(0)

    if method == 'cosine':
        cosine_similarity = torch.matmul(input_vector, embedding_weight.T)
        norm_input_vector = input_vector.norm(dim=2).unsqueeze(2).expand(
            input_vector.shape[0], input_vector.shape[1], embedding_weight.shape[0])
        norm_embedding = embedding_weight.norm(dim=1).reshape(1, 1, -1).expand(
            input_vector.shape[0], input_vector.shape[1], embedding_weight.shape[0])
        norms = norm_input_vector * norm_embedding
        cosine_similarity = cosine_similarity / torch.max(norms, eps * torch.ones_like(norms))
        return cosine_similarity.argmax(dim=2)
    elif method == 'norm':
        return torch.cdist(input_vector, embedding_weight).argmin(dim=2)


def check_results_topk(input_vector, embedding_weight, k=5, method='cosine', eps=1e-8):
    """
    Recover top-k token IDs from the inverted embedding vectors.

    :param input_vector: Tensor of shape [B, L, H] or [L, H].
    :param embedding_weight: Tensor of shape [V, H].
    :param k: Number of top candidates.
    :param method: 'cosine' or 'norm'.
    :param eps: Small value to avoid division by zero.
    :return: Tensor of shape [B, L, k], the top-k recovered token IDs.
    """
    if len(input_vector.shape) == 2:
        input_vector = input_vector.unsqueeze(0)

    if method == 'cosine':
        cosine_similarity = torch.matmul(input_vector, embedding_weight.T)
        norm_input_vector = input_vector.norm(dim=2).unsqueeze(2).expand(
            input_vector.shape[0], input_vector.shape[1], embedding_weight.shape[0])
        norm_embedding = embedding_weight.norm(dim=1).reshape(1, 1, -1).expand(
            input_vector.shape[0], input_vector.shape[1], embedding_weight.shape[0])
        norms = norm_input_vector * norm_embedding
        cosine_similarity = cosine_similarity / torch.max(norms, eps * torch.ones_like(norms))
        return cosine_similarity.topk(k, dim=2).indices
    elif method == 'norm':
        distances = torch.cdist(input_vector, embedding_weight)
        return distances.topk(k, dim=2, largest=False).indices


def compute_svd_basis(embedding_weight):
    """
    Compute SVD basis vectors from the embedding weight matrix.

    :param embedding_weight: Tensor of shape [V, H], the token embedding matrix.
    :return: Tensor of shape [H, H], the right singular vectors (transposed).
    """
    U, s, Vt = torch.linalg.svd(embedding_weight.float(), full_matrices=False)
    # Keep float32: the basis is multiplied with the float32 optimization
    # variable (`tbs_to_invert_vector_*`), and the embedding table itself is
    # bf16 for a bf16 model — casting the basis down breaks that matmul. The
    # basis is only [H, H], so float32 costs nothing.
    return Vt


# ==============================
# DEML-specific utility functions
# ==============================

def compute_embedding_range(embedding_weight, top_k=10):
    """
    Compute the per-dimension value range of the embedding matrix.
    Used by DEML to build the ReLU boundary constraint.

    :param embedding_weight: Tensor of shape [V, H].
    :param top_k: Use the k-th extreme value as the boundary (more robust than absolute min/max).
    :return: (left_range, right_range) each of shape [H].
    """
    embed_np = embedding_weight.cpu().float().numpy()
    # left_range: k-th smallest value per dimension
    part_idx_lo = np.argpartition(embed_np, top_k, axis=0)[:top_k]
    vals_lo = np.take_along_axis(embed_np, part_idx_lo, axis=0)
    left_range = torch.tensor(vals_lo.max(axis=0), dtype=embedding_weight.dtype)  # the top_k-th smallest

    # right_range: k-th largest value per dimension
    part_idx_hi = np.argpartition(embed_np, -top_k, axis=0)[-top_k:]
    vals_hi = np.take_along_axis(embed_np, part_idx_hi, axis=0)
    right_range = torch.tensor(vals_hi.min(axis=0), dtype=embedding_weight.dtype)  # the top_k-th largest

    return left_range, right_range


def init_weight_mask(recover_length, method="linear", device='cpu'):
    """
    Create a per-position weight mask for the DEML weighted cosine loss.

    :param recover_length: Total sequence length.
    :param method: 'linear' (uniform weight) or 'exponential'.
    :param device: Target device.
    :return: Tensor of shape [recover_length].
    """
    if method == "linear":
        weight_mask = torch.ones(recover_length, device=device)
    elif method == "exponential":
        weight_mask = torch.ones(recover_length, device=device) / recover_length
    elif method == "none":
        weight_mask = torch.ones(recover_length, device=device) / recover_length
    else:
        raise ValueError(f"Unknown weight mask method: {method}")
    return weight_mask


def _resolve_base_model(model):
    """
    Resolve the bare transformer backbone from various wrapper types
    (CausalLM, SequenceClassification, PeftModel, etc.).

    The returned model accepts ``input_ids`` / ``inputs_embeds`` and
    returns ``output_hidden_states`` — it does **not** have a task-specific
    head, so ``.logits`` from its output are the raw hidden states, not
    classification or LM logits.
    """
    from peft import PeftModel as _PeftModel
    # Unwrap PeftModel first
    raw = model
    if isinstance(raw, _PeftModel):
        raw = raw.base_model.model  # the inner HF model

    # For CausalLM / Seq2SeqLM the transformer body is usually at `model.model`
    # For BertForSequenceClassification it is at `model.bert`
    # For RobertaForSequenceClassification it is at `model.roberta`
    # The HF convention exposes it via the first child whose name is NOT the head.
    # A reliable heuristic: if the wrapper has a `.model` attribute that is an
    # nn.Module (and is not the wrapper itself), use it; otherwise try common
    # attribute names.
    import torch.nn as _nn
    for attr in ('model', 'bert', 'roberta', 'transformer', 'gpt_neox',
                 'llama', 'mistral', 'qwen2', 'phi'):
        child = getattr(raw, attr, None)
        if child is not None and isinstance(child, _nn.Module) and child is not raw:
            return child
    # Fallback: return the model itself (will still work if it supports
    # output_hidden_states)
    return raw


def _model_supports_causal_lm(model):
    """Return True if *model* is a causal-LM whose ``.logits`` are next-token
    predictions over the full vocabulary."""
    cls_name = type(model).__name__.lower()
    return 'causallm' in cls_name or 'gpt' in cls_name


def deml_refinement(recovered_ids, target_hidden_states, embedding_weight,
                    model, attention_mask, target_layer,
                    top_k_cos=10, top_k_ppl=10, use_perplexity=True):
    """
    DEML post-optimization refinement: for each token position, try replacing
    with top-k cosine candidates (and optionally perplexity-based candidates),
    then pick the one whose forward hidden state best matches the target.

    This is the "invert_and_find_best" step from the original DEML code.

    **Important**: ``model`` must be the *original, unobfuscated* pretrained
    model whose vocabulary matches ``embedding_weight`` and ``recovered_ids``.
    Do **not** pass the defense model here — its vocabulary may be shuffled,
    causing token-ID / embedding mismatches.

    Works with any HuggingFace model type (CausalLM, SequenceClassification,
    TokenClassification, …).  Perplexity-based candidates are only generated
    when the model is a CausalLM; for other model types this step is silently
    skipped even if ``use_perplexity=True``.

    :param recovered_ids: Tensor [B, L], initial recovered token IDs (original vocab).
    :param target_hidden_states: Tensor [B, L, H], ground-truth hidden states.
    :param embedding_weight: Tensor [V, H], the *original* embedding matrix.
    :param model: The *original, unobfuscated* HF model (for forward passes
        and optional perplexity scoring).
    :param attention_mask: Tensor [B, L].
    :param target_layer: Which layer's hidden states to match.
    :param top_k_cos: Number of cosine-similarity candidates per position.
    :param top_k_ppl: Number of perplexity-based candidates per position.
    :param use_perplexity: Whether to also use LM perplexity candidates
        (only effective when *model* is a CausalLM).
    :return: Tensor [B, L], refined token IDs (original vocab).
    """
    B, L = recovered_ids.shape
    device = target_hidden_states.device
    refined_ids = recovered_ids.clone()

    base_model = _resolve_base_model(model)
    is_causal = _model_supports_causal_lm(model)

    for b in range(B):
        current_ids = refined_ids[b].tolist()  # length L
        seq_target = target_hidden_states[b]   # [L, H]

        for pos in range(L):
            if attention_mask is not None and attention_mask[b, pos].item() == 0:
                continue

            # --- Collect candidates ---
            # 1) Top-k by cosine similarity to the current token's embedding
            token_embed = embedding_weight[current_ids[pos]].detach().to(device)
            cos_scores = F.cosine_similarity(
                token_embed.float().unsqueeze(0),
                embedding_weight.float().to(device),
                dim=-1,
            )
            cos_candidates = cos_scores.topk(top_k_cos).indices.tolist()

            # 2) Perplexity-based candidates (next-token prediction from prefix)
            #    Only available for CausalLM models.
            ppl_candidates = []
            if use_perplexity and is_causal and pos > 0:
                prefix_ids = torch.tensor([current_ids[:pos]], device=device)
                with torch.no_grad():
                    logits = model(input_ids=prefix_ids).logits[:, -1, :]  # [1, V]
                    ppl_candidates = logits.topk(top_k_ppl, dim=-1).indices[0].tolist()

            all_candidates = list(dict.fromkeys(cos_candidates + ppl_candidates))

            if len(all_candidates) <= 1:
                continue

            # --- Evaluate each candidate via forward-pass hidden-state matching ---
            batch_ids_list = []
            for cand in all_candidates:
                trial = copy.copy(current_ids)
                trial[pos] = cand
                batch_ids_list.append(trial)

            batch_ids_tensor = torch.tensor(batch_ids_list, device=device)  # [C, L]
            with torch.no_grad():
                outputs = base_model(
                    input_ids=batch_ids_tensor,
                    output_hidden_states=True,
                )
                cand_hidden = outputs.hidden_states[target_layer][:, pos, :].to(device)  # [C, H]

            target_at_pos = seq_target[pos].unsqueeze(0)  # [1, H]
            sims = F.cosine_similarity(
                cand_hidden.float(), target_at_pos.float(), dim=-1
            )  # [C]
            best_idx = sims.argmax().item()
            current_ids[pos] = all_candidates[best_idx]

        refined_ids[b] = torch.tensor(current_ids, device=device)

    return refined_ids
