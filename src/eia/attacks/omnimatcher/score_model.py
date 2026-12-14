from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

inversion_score_model_map = {
    'roberta-base': 'EleutherAI/gpt-j-6b',
    'meta-llama/Llama-2-7b-hf': 'meta-llama/Llama-2-13b-hf',
    'Qwen/Qwen-7B': 'Qwen/Qwen-14B', # or 'deepseek-ai/deepseek-r1-distill-qwen-7b'
}

def build_rob2gpt():
    tok_rob = AutoTokenizer.from_pretrained('roberta-base')
    tok_gpt = AutoTokenizer.from_pretrained('gpt2')
    vocab_rob = tok_rob.get_vocab()
    vocab_gpt = tok_gpt.get_vocab()
    sorted_vocab_rob = sorted(list(tok_rob.get_vocab().items()), key=lambda t: t[1])

    set_gpt = set(vocab_gpt.keys())
    set_rob = set(vocab_rob.keys())
    # roberta vocab is strictly larget than gpt
    only_gpt = set_gpt - set_rob
    only_rob = set_rob - set_gpt
    assert(len(only_gpt) == 0)

    toks = [tok_gpt.eos_token if t[0] in only_rob else t[0] for t in sorted_vocab_rob]
    mapping = tok_gpt.convert_tokens_to_ids(toks)
    return torch.LongTensor(mapping)

def build_token_map(src, dst):
    tok_src = AutoTokenizer.from_pretrained(src)
    tok_dst = AutoTokenizer.from_pretrained(dst)
    vocab_src = tok_src.get_vocab()
    vocab_dst = tok_dst.get_vocab()
    sorted_vocab_src = sorted(list(tok_src.get_vocab().items()), key=lambda t: t[1])

    set_dst = set(vocab_dst.keys())
    set_src = set(vocab_src.keys())
    only_dst = set_dst - set_src
    only_src = set_src - set_dst
    # assert(len(only_dst) == 0)

    toks = [tok_dst.eos_token if t[0] in only_src else t[0] for t in sorted_vocab_src]
    mapping = tok_dst.convert_tokens_to_ids(toks)
    return torch.LongTensor(mapping)


class ScoreModel:
    def __init__(self, inversion_model_name, device):
        self.device = device
        self.inversion_model_name = inversion_model_name
        self.score_model_name = inversion_score_model_map[inversion_model_name]
        self.model = AutoModelForCausalLM.from_pretrained(
            self.score_model_name, dtype=torch.float16).to(self.device)
        self.model.eval()
        self.src2dst = build_token_map(self.inversion_model_name, self.score_model_name).to(self.device)

    def score(self, topk_ids_src):
        # B, L, K = 2, 6, 5
        # draft_ids = torch.randint(0, 50265, (B, L), device=self.device)
        # topk_ids = torch.randint(0, 50265, (B, L, K), device=self.device)
        B, L, K = topk_ids_src.shape
        draft_ids_src = topk_ids_src[:, :, 0]

        topk_ids_dst = self.src2dst[topk_ids_src]
        draft_ids_dst = self.src2dst[draft_ids_src]

        out = self.model(input_ids=draft_ids_dst, output_hidden_states=False)
        logits = out.logits # (B, L, V)
        scores = logits.gather(2, topk_ids_dst) # (B, L, K)

        return scores

