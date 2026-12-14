from transformers import PreTrainedTokenizer, DataCollatorWithPadding, default_data_collator
from datasets import Dataset, DatasetDict
from torch.utils.data import DataLoader
from collections import Counter
from tqdm import tqdm
import torch
from copy import deepcopy

from . import samples
from ..utils.shuffled_tokenizer import ShuffledTokenizer
from ..utils import IGNORE_ID


def tokenize_gen(examples, tokenizer: PreTrainedTokenizer, prompt_only, padding=False, truncation=True,
                 max_length=None, chat=False):
    """
    Tokenize generation-task texts.

    :param chat: If True, apply the tokenizer's chat template before tokenizing.
        When chat=True the template handles BOS/EOS and role markers, so manual
        special-token insertion is skipped.

    When prompt_only=False, the function concatenates prompt + input + labels,
    tokenizes them together, and ensures the total length does not exceed max_length.
    Length budget is allocated with the following priority:
      1) labels:  up to 1/4 of max_length (truncated if longer)
      2) prompt:  remaining budget after labels (truncated if longer)
      3) input:   remaining budget after prompt + labels (truncated if longer)
    A 'labels' field is created where the tokens corresponding to input + prompt
    are set to IGNORE_ID (-100) and the labels part keeps its original token ids.
    """
    n = len(examples['prompt'])
    prompts = examples['prompt']
    has_input = 'input' in examples and examples['input'] is not None

    # --- prompt-only: just tokenize the prompt text (optionally via chat template) ---
    if prompt_only:
        texts = [prompts[i] + "\n\n" + examples['input'][i] for i in range(n)] if has_input else prompts
        if chat:
            texts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True,
                )
                for t in texts
            ]
        enc_full = tokenizer(texts, padding=padding, truncation=truncation, max_length=max_length, add_special_tokens=False)
        return enc_full

    # --- full (prompt + labels): build input_ids and labels ---
    answers = examples['labels']
    all_input_ids, all_attention_mask, all_labels = [], [], []

    # Separator "\n\n" used to delimit prompt↔input and input↔response.
    # Always compute it — even without input, a separator is needed between
    # prompt and response so the model can distinguish them.
    sep_ids = tokenizer("\n\n", add_special_tokens=False)['input_ids']

    for i in range(n):
        user_text = prompts[i] + ("\n\n" + examples['input'][i] if has_input else "")

        if chat:
            # Chat template handles BOS/EOS and role markers automatically.
            # Tokenize prompt-only and full conversation, then derive labels
            # by masking the prompt portion (prompt_ids is a prefix of full_ids).
            # ShuffledTokenizer.apply_chat_template already shuffles input_ids.
            prompt_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=True, add_generation_prompt=True,
            )['input_ids']
            full_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text},
                 {"role": "assistant", "content": answers[i]}],
                tokenize=True, add_generation_prompt=False,
            )['input_ids']
            plen = min(len(prompt_ids), len(full_ids))
            labels = [IGNORE_ID] * plen + full_ids[plen:]
            if max_length is not None:
                full_ids = full_ids[:max_length]
                labels = labels[:max_length]
        else:
            # Manual BOS/EOS with budget allocation.
            prompt_ids = tokenizer(prompts[i], add_special_tokens=False)['input_ids']
            label_ids = tokenizer(answers[i], add_special_tokens=False)['input_ids']
            input_ids_raw = (tokenizer(examples['input'][i], add_special_tokens=False)['input_ids']
                             if has_input else [])
            bos_id = tokenizer.bos_token_id   # None for models like Qwen that don't use BOS
            eos_id = tokenizer.eos_token_id

            if max_length is not None:
                n_special = (1 if bos_id is not None else 0) + (1 if eos_id is not None else 0)
                # sep_ids may appear twice: prompt↔input and input↔response
                n_sep = len(sep_ids) * (2 if has_input else 1)
                usable = max_length - n_special - n_sep
                label_ids = label_ids[:max(usable // 4, 0)]
                remaining = usable - len(label_ids)
                prompt_ids = prompt_ids[:max(remaining, 0)]
                remaining -= len(prompt_ids)
                input_ids_raw = input_ids_raw[:max(remaining, 0)]

            input_part_len = len(input_ids_raw)

            # Separator between prompt and input: only when input is non-empty
            # (avoids a redundant double-separator when input happens to be "")
            input_sep = sep_ids if has_input and input_part_len > 0 else []

            # Build sequence: [BOS] + prompt + [sep] + input + [sep] + labels + [EOS]
            full_ids = []
            if bos_id is not None:
                full_ids.append(bos_id)
            full_ids += prompt_ids + input_sep + input_ids_raw + sep_ids + label_ids
            if eos_id is not None:
                full_ids.append(eos_id)

            # Labels: IGNORE_ID for (BOS + prompt + input_sep + input + sep), real ids for (labels + EOS)
            ignore_len = ((1 if bos_id is not None else 0) + len(prompt_ids) + len(input_sep)
                          + input_part_len + len(sep_ids))
            labels = [IGNORE_ID] * ignore_len + label_ids
            if eos_id is not None:
                labels.append(eos_id)

        all_input_ids.append(full_ids)
        all_attention_mask.append([1] * len(full_ids))
        all_labels.append(labels)

    enc_full = {
        'input_ids': all_input_ids,
        'attention_mask': all_attention_mask,
        'labels': all_labels,
    }
    if isinstance(tokenizer, ShuffledTokenizer):
        enc_full['original_input_ids'] = [
            tokenizer.shuffled_to_original(ids) for ids in all_input_ids
        ]
    return enc_full


def tokenize_clf_sent(examples, tokenizer: PreTrainedTokenizer, padding=False, truncation=True, max_length=None):
    """
    Tokenize the texts.

    :param examples: A list of samples; might be a dict of lists if there are multiple fields.
    """
    prompts = examples['prompt']
    enc_prompts = tokenizer(prompts, padding=padding, truncation=truncation, max_length=max_length)

    return enc_prompts



def tokenize_clf_token(examples, tokenizer: PreTrainedTokenizer, label_all_tokens=False, padding=False, truncation=True, max_length=None):
    """
    Tokenize the texts.

    :param examples: A list of samples; might be a dict of lists if there are multiple fields.
    """
    n = len(examples['prompt'])
    prompts = examples['prompt']
    tokenized = tokenizer(prompts, padding=padding, truncation=truncation, max_length=max_length, is_split_into_words=True)
    all_labels = []
    for i, labels in enumerate(examples["labels"]):
        word_ids = tokenized.word_ids(batch_index=i)  # Original word index that correspond to a subword, or None
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                # special tokens such as [CLS], [SEP]
                label_ids.append(IGNORE_ID)
            elif word_idx != previous_word_idx:
                # First subword of each original word
                label_ids.append(labels[word_idx])
            else:
                # Subsequent subwords of each origianl word, they will be ignored during learning
                label_ids.append(labels[word_idx] if label_all_tokens else IGNORE_ID)
            previous_word_idx = word_idx
        all_labels.append(label_ids)

    tokenized["labels"] = all_labels

    return tokenized



class SanitizedDataCollator(DataCollatorWithPadding):
    def __init__(self, *args, task_style=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_style = task_style

    def __call__(self, features):
        orig = None
        if 'original_input_ids' in features[0]:
            orig = [f.pop("original_input_ids") for f in features]
        labels = None
        if (self.task_style == 'clf-token' or self.task_style == 'gen') and 'labels' in features[0]:
            labels = [f.pop('labels') for f in features]

        # # print('features: ', features)
        # for f in features:
        #     id_len = len(f['input_ids'])
        #     label_len = len(f['labels'])
        #     if id_len != label_len:
        #         print(f'id ({id_len}): {f['input_ids']}')
        #         print(f'id ({label_len}): {f['labels']}')
        batch = super().__call__(features)

        if orig is not None:
            max_len = max(len(seq) for seq in orig)
            padded_orig = [seq + [self.tokenizer.pad_token_id] * (max_len - len(seq)) for seq in orig]
            batch['original_input_ids'] = torch.tensor(padded_orig, dtype=batch['input_ids'].dtype)
        if labels is not None:
            max_len = max(len(seq) for seq in labels)
            padded_labels = [seq + [IGNORE_ID] * (max_len - len(seq)) for seq in labels]
            batch['labels'] = torch.tensor(padded_labels, dtype=torch.int64)
            if self.task_style == 'gen' and batch['labels'].shape != batch['input_ids'].shape:
                raise ValueError(f"inpud_ids and labels have inconsistent shape: {batch['input_ids'].shape} vs {batch['labels'].shape}")

        return batch


class DatasetProcessor:
    def __init__(self, dataset: Dataset, task_style):
        """
        :param task_style: 'clf-sent', 'clf-token', or 'gen'.
        """
        self.dataset = dataset
        assert task_style in ['clf-sent', 'clf-token', 'gen'], f"Unknown task style: {task_style}"
        self.task_style = task_style

    def tokenize(self, tokenizer: PreTrainedTokenizer | ShuffledTokenizer,
                 prompt_only, padding=False, truncation=True, max_length=None,
                 load_from_cache_file=False, verbose=False, chat=False):
        
        remove_columns=['prompt']
        if 'input' in self.dataset.column_names:
            remove_columns.append('input')
        if (prompt_only or self.task_style == 'gen') and 'labels' in self.dataset.column_names:
            remove_columns.append('labels')

        if self.task_style == 'clf-sent':
            tokenize = tokenize_clf_sent
            fn_kwargs = {'tokenizer': tokenizer, 'padding': padding, 'max_length': max_length, 'truncation': truncation}
        elif self.task_style == 'clf-token':
            tokenize = tokenize_clf_token
            fn_kwargs = {'tokenizer': tokenizer, 'padding': padding, 'max_length': max_length, 'truncation': truncation, 'label_all_tokens': False}
        else:
            tokenize = tokenize_gen
            fn_kwargs = {'tokenizer': tokenizer, 'padding': padding, 'max_length': max_length, 'truncation': truncation, 'prompt_only': prompt_only, 'chat': chat}
        self.dataset = self.dataset.map(
            tokenize,
            fn_kwargs = fn_kwargs,
            batched=True,
            remove_columns=remove_columns,
            load_from_cache_file=load_from_cache_file,
            desc="Tokenizing",
        )
        print("Dataset fingerprint after tokenize: ", self.dataset._fingerprint)
        # If tokenizer is not shuffled, we should just copy the input_ids to original_input_ids for future processing
        if not isinstance(tokenizer, ShuffledTokenizer):
            self.dataset = self.dataset.add_column('original_input_ids', self.dataset['input_ids'])

        if verbose:
            sampled = samples(self.dataset, batch=1)[0]
            print("Samples of the dataset: \n", sampled)

            # Decode the sampled batch's input_ids back to text so the user can
            # visually inspect the prompt/answer/template format.
            ids = sampled.get('input_ids')
            if ids is not None:
                print("\n--- Decoded text ---")
                print(tokenizer.decode(ids, skip_special_tokens=False))
                print("--- end ---\n")

        return self
    
    def apply(self, *args, **kwargs):
        self.dataset = self.dataset.map(*args, **kwargs)
        print("Dataset fingerprint after map: ", self.dataset._fingerprint)
        d = samples(self.dataset, batch=1)
        print("Sanitized samples of the dataset: \n")
        for s in d:
            print(s)
        return self
    
    def finalize_dataloader(self, tokenizer: PreTrainedTokenizer, batch_size=128, shuffle=True):
        collator = SanitizedDataCollator(tokenizer, pad_to_multiple_of=None, task_style=self.task_style)
        
        loader = DataLoader(
            self.dataset, shuffle=shuffle, collate_fn=collator, batch_size=batch_size
        )
        return loader


# def dataset2dataloader(dataset: Dataset, tokenizer, batch_size=128, shuffle=True, uniform_max_length=None, renamed_columns={}, verbose=False):
#     if uniform_max_length is not None:
#         max_length = uniform_max_length
#         padding = "max_length"
#         collator = default_data_collator
#     else:
#         max_length = None
#         padding = False
#         collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=None)

#     dataset = dataset.rename_columns(renamed_columns)
#     removed_columns = list(set(dataset.column_names) - set(renamed_columns.values()))
#     processed_dataset = dataset.map(
#         tokenize,
#         fn_kwargs = {'tokenizer': tokenizer, 'padding': padding, 'max_length': max_length},
#         batched=True,
#         remove_columns=removed_columns,
#         desc="Tokenizing",
#     )

#     if verbose:
#         print("Samples of the dataset: \n", samples(processed_dataset, batch=1)[0])
    
#     loader = DataLoader(
#         processed_dataset, shuffle=shuffle, collate_fn=collator, batch_size=batch_size
#     )
#     return loader


# def datasets2dataloaders(dataset: DatasetDict, tokenizer, batch_size=128, shuffle=True, uniform_max_length=None, renamed_columns={}, verbose=False):
#     loaders = {}
#     for k, v in dataset.items():
#         loaders[k] = dataset2dataloader(v, tokenizer, batch_size=batch_size, 
#                                         shuffle=shuffle, uniform_max_length=uniform_max_length, 
#                                         renamed_columns=renamed_columns, verbose=verbose)
#     return loaders


def count_token_frequency(dataset: Dataset, tokenizer):
    pro_bar = tqdm(range(len(dataset)), desc="Counting token frequency")
    vocab = Counter()
    for sample in dataset:
        text = sample['prompt'] + '\n' + sample['labels'] if isinstance(sample['labels'], str) else sample['prompt']
        if isinstance(text, str):
            tokens = tokenizer.tokenize(text)
        elif isinstance(text, list):
            tokens = []
            for word in text:
                tokens.extend(tokenizer.tokenize(word))
        else:
            raise ValueError(f"Unknown type: {type(text)}")
        for token in tokens:
            vocab[token] += 1
        pro_bar.update(1)
    for token in tokenizer.vocab:
        vocab[token] += 1
    return vocab
