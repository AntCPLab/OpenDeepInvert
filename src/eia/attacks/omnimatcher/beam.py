import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ...model_mapping import model_lookup
from ...utils import ensure_special_tokens


@torch.no_grad()
def beam_search(
    model,
    cand_tokens: torch.LongTensor,   # (B, L, K)
    beam_size: int,
):
    """
    Use causal LM + KV cache + beam search
    Decode to optimal sequences (B, L) from candidates (B, L, K).

    :param model: AutoModelForCausalLM, need to support past_key_values
    :param cand_tokens: LongTensor, shape (B, L, K), each position has K candidate token ids
    :param beam_size: beam size
    :pad_token_id: used for initialization

    :return best_sequences: LongTensor, shape (B, L)
    """
    device = next(model.parameters()).device
    cand_tokens = cand_tokens.to(device)

    B, L, K = cand_tokens.shape
    assert K > 0
    assert beam_size > 0
    assert beam_size >= K

    pad_token_id = model.config.pad_token_id

    # ===== 1. Initialize beam =====
    # Keep beam candidate sequences of all samples
    # Shape: (B, beam_size, L)
    beam_tokens = torch.full(
        (B, beam_size, L),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )

    # beam score: shape (B, beam_size)
    beam_scores = torch.zeros(B, beam_size, dtype=torch.float32, device=device)

    past_key_values = None

    # # ===== 2. i = 0: special initialization =====
    # # 0th tokens are always the speical bos token
    # # beam_tokens[:, :, 0] = bos_token_id
    # # Set 1st tokens to be the first semantic tokens: we take their top-1 candidates now, but will try to search for better ones
    # first_tokens = cand_tokens[:, 0, 0]    # (B,)
    # beam_tokens[:, :, 0] = first_tokens.unsqueeze(1).expand(B, beam_size)

    # # Now take the first token as the input, and send to model
    # cur_input_ids = beam_tokens[:, :, 0].reshape(B * beam_size, 1)
    # outputs = model(input_ids=cur_input_ids)
    # logits = outputs.logits # (B*beam_size, 1, vocab)

    # # Take out the last token scores, which will be used to search for best ones within the constrained K candidates
    # last_logits = logits[:, -1, :]  # (B*beam_size, vocab)
    # log_probs = F.log_softmax(last_logits, dim=-1)  # (B*beam_size, vocab)

    # for b in range(B):
    #     flat_idx = b * beam_size
    #     cand_ids = cand_tokens[b, 0, :]  # (K,)
    #     cand_log_probs = log_probs[flat_idx, cand_ids]  # (K,)

    #     topk_scores, topk_idx = torch.topk(
    #         cand_log_probs, k=min(beam_size, K), dim=0
    #     )

    #     # Fill the beam
    #     num_filled = topk_scores.size(0)  # this could be < beam_size
    #     beam_tokens[b, :num_filled, 0] = cand_ids[topk_idx]
    #     beam_scores[b, :num_filled] = topk_scores

    #     # if K < beam_size，remaining beams just keep pad and 0 score
    #     if num_filled < beam_size:
    #         beam_tokens[b, num_filled:, 0] = pad_token_id

    beam_tokens[:, :K, 0] = cand_tokens[:, 0, :]

    past_key_values = None

    # ===== 3. i=1..L-1 =====
    for i in range(1, L):
        # the next token to feed into model is beam_tokens[:, :, i-1]
        # Shape: (B, beam_size)
        prev_tokens = beam_tokens[:, :, i - 1].reshape(B * beam_size, 1)  # (B*beam_size, 1)

        # Use KV cache，only need to send a new token
        outputs = model(
            input_ids=prev_tokens,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = outputs.logits  # (B*beam_size, 1, vocab)
        past_key_values = outputs.past_key_values

        # current logits -> log_probs
        last_logits = logits[:, -1, :]  # (B*beam_size, vocab)
        log_probs = F.log_softmax(last_logits, dim=-1)  # (B*beam_size, vocab)

        # For each sample b and beam m，extend its scores to candiates cand_tokens[b, i, :]
        # new_beam_scores: (B, beam_size*K)
        # new_beam_tokens: (B, beam_size*K, L)
        new_beam_scores = torch.full(
            (B, beam_size * K),
            float('-inf'),
            device=device,
        )
        new_beam_tokens = beam_tokens.new_empty(B, beam_size * K, L)

        # Calculate candidate new scores
        for b in range(B):
            for m in range(beam_size):
                base_score = beam_scores[b, m]
                flat_idx = b * beam_size + m

                cand_ids = cand_tokens[b, i, :]  # (K,)
                cand_log_probs = log_probs[flat_idx, cand_ids]  # (K,)

                # The range to write into new_beam_*: [m*K : (m+1)*K)
                start = m * K
                end = (m + 1) * K

                # Extend sequence: last step has 0..i-1 tokens, now fill in the i-th token
                # beam_tokens[b, m, :] -> copy K times
                new_beam_tokens[b, start:end, :] = beam_tokens[b, m, :].unsqueeze(0).expand(K, L)
                new_beam_tokens[b, start:end, i] = cand_ids  # Fill in the i-th one

                # Accumulate scores
                new_beam_scores[b, start:end] = base_score + cand_log_probs

        # For each sample b, select top beam_size beams among new_beam_scores[b]
        next_beam_tokens = beam_tokens.new_empty(B, beam_size, L)
        next_beam_scores = torch.empty(B, beam_size, device=device, dtype=torch.float32)

        # For re-indexing KV cache
        new_flat_indices = torch.empty(B, beam_size, dtype=torch.long, device=device)

        for b in range(B):
            scores_b = new_beam_scores[b]  # (beam_size*K,)
            topk_scores, topk_idx = torch.topk(scores_b, k=beam_size, dim=0)

            # topk_idx is among 0..(beam_size*K-1)
            # corresponds to old idx (m_old, k_idx), m_old = topk_idx // K
            m_old = topk_idx // K  # (beam_size,)

            next_beam_tokens[b] = new_beam_tokens[b, topk_idx, :]
            next_beam_scores[b] = topk_scores

            # Record old flat index，used for re-indexing KV cache
            new_flat_indices[b] = b * beam_size + m_old

        # Update token & score
        beam_tokens = next_beam_tokens
        beam_scores = next_beam_scores

        # ===== Re-index KV cache =====
        # Now past_key_values has a batch dimension of (B*beam_size)，
        # We need to re-index it according to new_flat_indices

        # new_flat_indices: shape (B, beam_size) -> (B*beam_size,)
        new_flat_indices_flat = new_flat_indices.reshape(-1)  # (B*beam_size,)
        past_key_values = past_key_values.reorder_cache(new_flat_indices_flat)

    # ===== 4. Final output: for each sample, take the beam with highest score =====
    best_sequences = torch.empty(B, L, dtype=torch.long, device=device)
    for b in range(B):
        best_idx = torch.argmax(beam_scores[b])
        best_sequences[b] = beam_tokens[b, best_idx]

    return best_sequences  # (B, L)


score_model_map = {
    # 'roberta': 'EleutherAI/gpt-j-6b',
    'roberta': 'gpt2',
    'meta-llama/Llama-2-7b-hf': 'meta-llama/Llama-2-13b-hf',
    'Qwen/Qwen-7B': 'Qwen/Qwen-14B', # or 'deepseek-ai/deepseek-r1-distill-qwen-7b'
}

def build_token_map(tok_src, tok_dst):
    vocab_src = tok_src.get_vocab()
    vocab_dst = tok_dst.get_vocab()
    sorted_vocab_src = sorted(list(tok_src.get_vocab().items()), key=lambda t: t[1])
    sorted_vocab_dst = sorted(list(tok_dst.get_vocab().items()), key=lambda t: t[1])

    set_dst = set(vocab_dst.keys())
    set_src = set(vocab_src.keys())
    only_dst = set_dst - set_src
    only_src = set_src - set_dst
    # assert(len(only_dst) == 0)

    toks = [tok_dst.eos_token if t[0] in only_src else t[0] for t in sorted_vocab_src]
    src2dst_mapping = tok_dst.convert_tokens_to_ids(toks)

    toks = [tok_src.pad_token if t[0] in only_dst else t[0] for t in sorted_vocab_dst]
    dst2src_mapping = tok_src.convert_tokens_to_ids(toks)

    return torch.LongTensor(src2dst_mapping), torch.LongTensor(dst2src_mapping)

class Beam:
    def __init__(self, src_model_name, beam_size, candidate_size):
        self.src_model_name = model_lookup[src_model_name]
        self.beam_size = beam_size
        self.candidate_size = candidate_size
        self.score_model_name = score_model_map[src_model_name]
        self.model = AutoModelForCausalLM.from_pretrained(
            self.score_model_name, 
            device_map='auto',
            dtype=torch.bfloat16)
        self.model.eval()
        self.tok_dst = AutoTokenizer.from_pretrained(self.score_model_name)
        self.tok_src = AutoTokenizer.from_pretrained(self.src_model_name)
        ensure_special_tokens(self.tok_dst, self.model, pad=True)
        ensure_special_tokens(self.tok_src, pad=True)
        
        self.src2dst, self.dst2src = build_token_map(self.tok_src, self.tok_dst)

    def search(self, 
        cand_tokens: torch.LongTensor,   # (B, L, K)
    ):
        """
        :return src_best_tokens: shape (B, L)
        """
        cand_tokens = cand_tokens[:, :, :self.candidate_size]
        dst_cand_tokens = self.src2dst[cand_tokens.cpu()]
        dst_best_tokens = beam_search(self.model, dst_cand_tokens, self.beam_size)
        src_best_tokens = self.dst2src[dst_best_tokens.cpu()]
        return src_best_tokens.to(cand_tokens.device)