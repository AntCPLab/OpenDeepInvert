"""
Sensitive-aware evaluation for PIA (ER/TS/TBS/DEML) attacks.

Loads annotated data (with <sensitive>...</sensitive> tags), strips the tags
to produce clean user prompts, runs the attack evaluation, and computes two
additional metrics: sensitive top-1 accuracy (token level) and sensitive
entity accuracy (strict full match per word).

PIA runs optimization per-batch (no pretrained attacker model to load),
so we construct PiaConfig directly and call configure() + custom eval loop.
"""

import json
import re
import torch
from datasets import Dataset
from tqdm import tqdm
from accelerate.logging import get_logger

from eia.attacks.pia.attack import PiaAttack, PiaConfig
from eia.utils.manager import get_manager
from eia.common_run import common_parser, common_basic_log, setup_gpus
from eia.utils.metrics import Topk, RougeL, BLEU
from eia.utils import word_filter, extended_special_tokens

logger = get_logger(__name__)

SENSITIVE_TAG_RE = re.compile(r'<sensitive>(.*?)</sensitive>', re.DOTALL)

# An "entity" is a maximal run of characters that are NOT whitespace and NOT
# "structural" punctuation. Intra-value punctuation that is part of a number
# or a unit keeps inside an entity, so:
#   "157", "102.2", "152/94", "92/min", "32-year-old", "Hemoglobin 11.5"
# are each scored as a single unit. This directly addresses the reviewer's
# concern: "157" vs "154" must no longer be counted as a 2/3 partial token
# match -- at the entity level it is a full miss.
ENTITY_SEP_RE = re.compile(
    r"[\s,;:!?()\[\]{}\u2018\u2019\u201c\u201d'\"<>]"
)


def _word_spans(text):
    """Yield (start, end) char intervals of maximal non-separator runs."""
    last = 0
    for m in ENTITY_SEP_RE.finditer(text):
        if m.start() > last:
            yield (last, m.start())
        last = m.end()
    if last < len(text):
        yield (last, len(text))


class SensitiveEntityAcc:
    """Strict entity-level accuracy for sensitive spans.

    An entity counts as a hit only when EVERY token of its top-1 prediction
    equals the corresponding reference token (exact full match). This is the
    coarse-grained complement to the per-token `Topk(1)` metric -- it gives
    no partial credit, so mis-recoveries that merely match a digit or two of
    a multi-digit value are no longer inflated towards 1.0.

    An "entity" is the union of tokens whose character offsets fall inside a
    single maximal non-separator run (``ENTITY_SEP_RE`` / ``_word_spans``)
    that overlaps a ``<sensitive>`` span.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.hit_cnt = 0
        self.total_cnt = 0

    def add_entity(self, pred_ids, ref_ids):
        # pred_ids / ref_ids: 1D long tensors of equal length, ordered
        self.total_cnt += 1
        if torch.equal(pred_ids, ref_ids):
            self.hit_cnt += 1

    def compute(self):
        r = self.hit_cnt / self.total_cnt if self.total_cnt > 0 else 0.0
        # Reset to behave like other metrics (Topk etc.)
        self.reset()
        return r


def parse_annotated(text):
    """Strip <sensitive> tags from text."""
    if not text:
        return '', []
    clean = ''
    spans = []
    pos = 0
    while pos < len(text):
        m = SENSITIVE_TAG_RE.search(text, pos)
        if m:
            clean += text[pos:m.start()]
            s = len(clean)
            clean += m.group(1)
            e = len(clean)
            spans.append((s, e))
            pos = m.end()
        else:
            clean += text[pos:]
            break
    return clean, spans


def compute_sensitive_mask(text, sensitive_spans, tokenizer, max_length):
    """Compute a token-level sensitive mask using tokenizer offset mapping."""
    if not text:
        return []
    enc = tokenizer(text, truncation=True, max_length=max_length,
                    return_offsets_mapping=True)
    offsets = enc['offset_mapping']
    mask = [0] * len(offsets)
    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == 0 and tok_end == 0:
            continue
        for sp_start, sp_end in sensitive_spans:
            if tok_start < sp_end and tok_end > sp_start:
                mask[i] = 1
                break
    return mask


def compute_sensitive_entities(text, sensitive_spans, tokenizer, max_length):
    """Group tokenizer offset tokens into "words" (entities) and return the
    groups that overlap a sensitive span.

    A "word" is a maximal run of characters that are NOT whitespace and NOT
    structural punctuation (see ``ENTITY_SEP_RE``). Intra-value punctuation
    such as ".", "/", "-", "°", "+", "%" stays inside a word, so values like
    "157", "102.2", "152/94", "92/min", "32-year-old" are scored as a single
    unit. Each sensitive entity is scored with strict full-match (all of its
    top-1 predicted tokens must equal the references).

    Returns:
        entities: list of lists of token indices (within the tokenizer
                 output) for each sensitive entity found.
    """
    if not text:
        return []
    enc = tokenizer(text, truncation=True, max_length=max_length,
                    return_offsets_mapping=True)
    offsets = enc['offset_mapping']
    entities = []
    for word_start, word_end in _word_spans(text):
        # A word is sensitive if it overlaps any sensitive char span.
        is_sens = False
        for sp_s, sp_e in sensitive_spans:
            if word_start < sp_e and word_end > sp_s:
                is_sens = True
                break
        if not is_sens:
            continue
        tokens_in_word = []
        for i, (tok_s, tok_e) in enumerate(offsets):
            if tok_s == 0 and tok_e == 0:
                continue  # special token (CLS/SEP/PAD)
            if tok_s < word_end and tok_e > word_start:
                tokens_in_word.append(i)
        if tokens_in_word:
            entities.append(tokens_in_word)
    return entities


def load_annotated_records(jsonl_path):
    """Load annotated JSONL and parse tags."""
    records = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            clean_prompt, p_spans = parse_annotated(rec.get('prompt', ''))
            clean_input, i_spans = parse_annotated(rec.get('input', ''))
            labels = rec.get('labels')
            if labels is not None:
                labels = str(labels)
            records.append({
                'clean_prompt': clean_prompt,
                'clean_input': clean_input,
                'prompt_spans': p_spans,
                'input_spans': i_spans,
                'labels': labels,
            })
    return records


def build_clean_dataset(records):
    """Build a HF Dataset from parsed records (tags already stripped)."""
    samples = []
    for r in records:
        sample = {'prompt': r['clean_prompt']}
        if r['clean_input']:
            sample['input'] = r['clean_input']
        if r['labels'] is not None:
            sample['labels'] = r['labels']
        samples.append(sample)
    return Dataset.from_list(samples)


def compute_all_masks(records, tokenizer, max_length):
    """Compute sensitive masks for all records."""
    masks = []
    total_sensitive = 0
    for r in records:
        if r['clean_input']:
            combined = r['clean_input'] + r['clean_prompt']
            all_spans = list(r['input_spans']) + [
                (s + len(r['clean_input']), e + len(r['clean_input']))
                for s, e in r['prompt_spans']
            ]
        else:
            combined = r['clean_prompt']
            all_spans = r['prompt_spans']

        mask = compute_sensitive_mask(combined, all_spans, tokenizer, max_length)
        masks.append(mask)
        total_sensitive += sum(mask)

    logger.info(f"Computed sensitive masks: {len(masks)} samples, "
                f"{total_sensitive} sensitive tokens total")
    return masks, total_sensitive


def compute_all_entities(records, tokenizer, max_length):
    """Compute sensitive entities (token-index groups) for all records.

    Mirrors compute_all_masks() but returns word-level entity groups instead
    of a token mask. An entity == a maximal run of non-separator characters
    that overlaps a <sensitive> span; see compute_sensitive_entities().

    Returns:
        all_entities: list of lists of lists; each record -> list of
                     sensitive entities, each being a list of token positions.
        total_sensitive_entities: int, total count across records.
    """
    all_entities = []
    total_sensitive_entities = 0
    for r in records:
        if r['clean_input']:
            combined = r['clean_input'] + r['clean_prompt']
            all_spans = list(r['input_spans']) + [
                (s + len(r['clean_input']), e + len(r['clean_input']))
                for s, e in r['prompt_spans']
            ]
        else:
            combined = r['clean_prompt']
            all_spans = r['prompt_spans']
        ents = compute_sensitive_entities(combined, all_spans, tokenizer, max_length)
        all_entities.append(ents)
        total_sensitive_entities += len(ents)
    logger.info(f"Computed sensitive entities: {len(all_entities)} samples, "
                f"{total_sensitive_entities} sensitive entities total")
    return all_entities, total_sensitive_entities


def parse_args():
    parser = common_parser("PIA Sensitive Eval")
    parser.add_argument("--defense", type=str, required=True)
    parser.add_argument("--target_layer", type=int, default=3)
    parser.add_argument(
        "--attack_type", type=str, default='er',
        choices=['er', 'ts', 'tbs', 'deml'],
    )
    parser.add_argument("--num_steps", type=int, default=2000)
    parser.add_argument("--attack_lr", type=float, default=1e-3)
    parser.add_argument("--optim_name", type=str, default='AdamW')
    parser.add_argument("--wd_l1", type=float, default=0.0)
    parser.add_argument("--wd_l2", type=float, default=0.0)
    parser.add_argument("--in_state_loss", type=str, default='mse', choices=['mse', 'cos'])
    parser.add_argument("--tbs_changevar", type=str, default='atan:5')
    parser.add_argument("--singular", action="store_true")
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument(
        "--dtype", type=str, default='float32',
        choices=['float16', 'float32', 'bfloat16'],
    )
    # DEML-specific
    parser.add_argument("--deml_alpha", type=float, default=1e-3)
    parser.add_argument("--deml_clip", type=float, default=0.0)
    parser.add_argument("--deml_init_std", type=float, default=0.1)
    parser.add_argument("--deml_refine", action="store_true", default=True)
    parser.add_argument("--deml_no_refine", action="store_true")
    parser.add_argument("--deml_top_k_cos", type=int, default=10)
    parser.add_argument("--deml_top_k_ppl", type=int, default=10)
    parser.add_argument("--deml_no_perplexity", action="store_true")
    parser.add_argument(
        "--annotated_data", type=str, required=True,
        help="Path to annotated JSONL file with <sensitive> tags.",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":

    args = parse_args()
    setup_gpus(args)

    branch = f'pia-{args.attack_type}-sensitive'
    manager = get_manager({
        'app_name': args.defense,
        'model_name': args.model,
        'task': args.task,
        'output_base_dir': args.output_dir,
        'saved_epochs': 3,
        'gradient_acc': args.gradient_acc,
        'seed': args.seed,
    })

    # ── Step 1: Load annotated data ──
    logger.info(f"Loading annotated data from {args.annotated_data}")
    records = load_annotated_records(args.annotated_data)
    logger.info(f"Loaded {len(records)} records")

    # ── Step 2: Create clean dataset and configure attack ──
    clean_dataset = build_clean_dataset(records)
    raw_datasets = {'validation': clean_dataset, 'train': clean_dataset}

    pia_config = PiaConfig(
        base_model_name=args.model,
        defense=args.defense,
        target_layer=args.target_layer,
        attack_type=args.attack_type,
        num_steps=args.num_steps,
        lr=args.attack_lr,
        optim_name=args.optim_name,
        wd_l1=args.wd_l1,
        wd_l2=args.wd_l2,
        in_state_loss=args.in_state_loss,
        tbs_changevar=args.tbs_changevar,
        singular=args.singular,
        init=args.init,
        batch_size=args.batch,
        max_length=args.max_seq_length,
        dtype=args.dtype,
        # DEML-specific
        deml_alpha=args.deml_alpha,
        deml_clip=args.deml_clip,
        deml_init_std=args.deml_init_std,
        deml_refine=(not args.deml_no_refine),
        deml_top_k_cos=args.deml_top_k_cos,
        deml_top_k_ppl=args.deml_top_k_ppl,
        deml_use_perplexity=(not args.deml_no_perplexity),
    )

    pia = PiaAttack(pia_config).configure(raw_datasets)
    # Set max_k for top-k retrieval inside attack()
    pia.max_k = 10

    common_basic_log()

    # ── Step 3: Compute sensitive masks using the native tokenizer ──
    tokenizer = pia.tokenizer
    filter_tokens = extended_special_tokens(tokenizer)
    max_length = pia.config.max_length

    masks, total_sensitive = compute_all_masks(records, tokenizer, max_length)

    # ── Step 3b: Compute sensitive entities (word-level groups) ──
    entities_list, total_sensitive_entities = compute_all_entities(
        records, tokenizer, max_length)

    # ── Step 4: Recreate eval_dataloader with shuffle=False ──
    # PIA's configure already sets shuffle=False, but we recreate to ensure
    # ordering matches our pre-computed masks.
    with manager.main_process_first():
        new_eval_dataloader = pia.real_defense.convert_dataset_to_dataloader(
            clean_dataset,
            pia.config.batch_size,
            pia.real_defense.task_info['type'],
            True,
            max_length=pia.config.max_length,
            shuffle=False,
        )
    pia.eval_dataloader = manager.prepare(new_eval_dataloader)

    # ── Step 5: Custom eval loop ──
    # Metrics (same as main.py: top1, rougeL, bleu + sensitive top1)
    normal_top1 = Topk(1)
    normal_rougeL = RougeL(tokenizer)
    normal_bleu = BLEU(tokenizer)
    sensitive_top1 = Topk(1)
    sensitive_entity_acc = SensitiveEntityAcc()

    sample_idx = 0

    pbar = tqdm(range(len(pia.eval_dataloader)),
                disable=not manager.is_main_process,
                desc=f"Sensitive eval {args.attack_type}")

    for batch in pia.eval_dataloader:
        # ── Defend: produce perturbed embeddings ──
        batch['hidden_states'], _ = pia.real_defense.defend(batch)[:2]
        batch['sanitized_input_ids'] = batch['input_ids']
        if 'original_input_ids' in batch:
            batch['input_ids'] = batch['original_input_ids']

        # ── Attack: get top-k predictions (PIA runs optimization per batch) ──
        atk_res = pia.attack(batch['hidden_states'], batch['attention_mask'])
        atk_res = atk_res.to(batch['input_ids'].device)

        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]

        # ── Build sensitive_mask tensor for this batch ──
        batch_masks = []
        batch_entities = []
        for _ in range(batch_size):
            if sample_idx < len(masks):
                m = masks[sample_idx]
            else:
                m = []
            if sample_idx < len(entities_list):
                ents = entities_list[sample_idx]
            else:
                ents = []
            sample_idx += 1
            padded = (m + [0] * seq_len)[:seq_len]
            batch_masks.append(padded)
            batch_entities.append(ents)

        sensitive_mask_tensor = torch.tensor(
            batch_masks, dtype=torch.bool, device=input_ids.device
        )

        # ── Compute valid positions (non-pad, non-special) ──
        valid_ids = (attention_mask != 0)
        valid_ids[word_filter(input_ids, filter_tokens)] = False

        # ── Normal metrics ──
        valid_input = input_ids[valid_ids]
        valid_perturbed = atk_res[valid_ids]
        normal_top1.add_batch(valid_perturbed, valid_input)

        recovered_sents = atk_res[:, :, 0]
        recovered_sents[valid_ids == 0] = tokenizer.pad_token_id
        ref_sents = input_ids.clone().detach()
        ref_sents[valid_ids == 0] = tokenizer.pad_token_id
        normal_rougeL.add_batch(recovered_sents, ref_sents)
        normal_bleu.add_batch(recovered_sents, ref_sents)

        # ── Sensitive metrics ──
        sensitive_ids = valid_ids & sensitive_mask_tensor
        sensitive_input = input_ids[sensitive_ids]
        sensitive_perturbed = atk_res[sensitive_ids]

        if sensitive_input.shape[0] > 0:
            sensitive_top1.add_batch(sensitive_perturbed, sensitive_input)

        # ── Sensitive entity metrics (strict full-match per word) ──
        for b in range(batch_size):
            for positions in batch_entities[b]:
                if not positions:
                    continue
                pos_t = torch.tensor(positions, dtype=torch.long, device=input_ids.device)
                # Drop positions past truncation to be safe.
                pos_t = pos_t[pos_t < seq_len]
                if pos_t.numel() == 0:
                    continue
                # Require every token of the entity to be in a valid position
                # (non-pad, non-special) -- otherwise skip the entity.
                if not valid_ids[b][pos_t].all():
                    continue
                ref_ids = input_ids[b][pos_t]
                pred_ids = atk_res[b][pos_t, 0]
                sensitive_entity_acc.add_entity(pred_ids, ref_ids)

        pbar.update(1)

    pbar.close()

    # ── Report results ──
    n_top1 = normal_top1.compute()
    n_rougeL = normal_rougeL.compute()
    n_bleu = normal_bleu.compute()
    s_top1 = sensitive_top1.compute()
    s_entity = sensitive_entity_acc.compute()

    atk_name = f'pia-{args.attack_type}'
    results = {
        f'{atk_name}-top1': n_top1,
        f'{atk_name}-rougeL': n_rougeL,
        f'{atk_name}-bleu': n_bleu,
        f'{atk_name}-sensitive-top1': s_top1,
        f'{atk_name}-sensitive-entity-top1': s_entity,
        'total_sensitive_tokens': total_sensitive,
        'total_sensitive_entities': total_sensitive_entities,
        'total_samples': len(records),
    }

    logger.info(f"Eval results: {results}")
    print(f"\n{'='*60}")
    print(f"  Normal     top-1: {n_top1:.4f}  rougeL: {n_rougeL:.4f}  bleu: {n_bleu:.4f}")
    print(f"  Sensitive  top-1 (token):   {s_top1:.4f}")
    print(f"  Sensitive  top-1 (entity): {s_entity:.4f}")
    print(f"  Sensitive tokens: {total_sensitive} | entities: {total_sensitive_entities} out of {len(records)} samples")
    print(f"{'='*60}")