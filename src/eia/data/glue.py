import math
import torch
import datasets
from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer, BertForMaskedLM, BertTokenizerFast
import evaluate
import copy

from ..utils.metrics import MaskSeqevalMetric

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

task_config = {
    # Sentence-level binary classification
    'sst2': {'type': 'clf-sent', 'path': 'glue', 'name': 'sst2', 
             'num_labels': 2, 'metric': 'accuracy', 'use_lora': False,
             'prompt': ['sentence'], 'input': [], 'rename_columns': {'label': 'labels'},
             'label_column': 'label'},
    # Sentence-level multi-class classification
    'agnews': {'type': 'clf-sent', 'path': 'ag_news', 'name': None,
               'num_labels': 4, 'metric': 'accuracy', 'use_lora': False,
               'prompt': ['text'], 'input': [], 'rename_columns': {'label': 'labels'},
               'label_column': 'label'},

    'conll2003': {'type': 'clf-token', 'path': 'lhoestq/conll2003', 'name': None,
                  'num_labels': 9, 'metric': 'seqeval', 'use_lora': False,
                  'prompt': ['tokens'], 'input': [], 'rename_columns': {'ner_tags': 'labels'},
                  'label_column': 'ner_tags'},

    # Generation
    'alpaca': {'type': 'gen', 'path': 'yahma/alpaca-cleaned', 'name': None, 
               'num_labels': 0, 'metric': 'rouge', 'use_lora': True,
               'prompt': ['instruction'], 'input': ['input'], 'rename_columns': {'output': 'labels'}},

    # [TODO] Set the 'type' attr to 'clf-sent' for a no-training evalution with 'roberta', otherwise
    # the defense would use a causal LM but the attack would use a masked LM for the 'roberta' model
    # 'medalpaca': {'type': 'clf-sent', 'path': 'medalpaca/medical_meadow_medqa', 'name': None,
    #             'num_labels': 1, 'metric': 'rouge',
    #             'prompt': ['input'], 'rename_columns': {}, 'label_column': None},
    'medalpaca': {'type': 'gen', 'path': 'medalpaca/medical_meadow_medqa', 'name': None,
                'num_labels': 0, 'metric': 'rouge', 'use_lora': True,
                'prompt': ['input'], 'input': [], 'rename_columns': {'output': 'labels'}},
    
    # [TODO] Set the 'type' attr to 'clf-sent' for a no-training evalution with 'roberta', otherwise
    # the defense would use a causal LM but the attack would use a masked LM for the 'roberta' model
    # 'email': {'type': 'clf-sent', 'path': 'corbt/enron-emails', 'name': None,
    #             'num_labels': 1, 'metric': 'rouge',
    #             'prompt': ['body'], 'rename_columns': {}, 'limit': 50000,
    #             'label_column': None},
    'email-raw': {'type': 'gen', 'path': 'corbt/enron-emails', 'name': None,
                'num_labels': 0, 'metric': 'rouge', 'use_lora': True,
                'prompt': ['body'], 'rename_columns': {}},
    'email-question': {'type': 'gen', 'path': 'corbt/enron_emails_sample_questions', 'name': None,
                'num_labels': 0, 'metric': 'rouge', 'use_lora': True,
                'prompt': ['question'], 'rename_columns': {}},

    'email': {'type': 'gen', 'path': None, 'name': None,
                'num_labels': 0, 'metric': 'rouge', 'use_lora': True,
                'prompt': ['question'], 'input': ['body'], 'rename_columns': {'answer': 'labels'}},

    # OOD data
    'wiki': {'type': '', 'path': 'wikimedia/wikipedia', 'name': '20231101.en',
             'use_lora': False, 'prompt': ['text'], 'rename_columns': {}}
}

def process_email(limit=5000, max_prompt_len=None):
    """Merge 'email-raw' and 'email-question' datasets into a single dataset.
    
    Matching: an email-raw sample is matched to an email-question sample when
    the raw sample's `message_id` is contained in the question sample's
    `message_ids` list.
    
    The merged samples keep only: message_id, body (from email-raw),
    question, answer (from email-question).
    
    Only the train splits are used; the result is capped at `limit` samples.

    Args:
        limit: Maximum number of merged samples to keep.
        max_prompt_len: If provided, the body is truncated so that
            len(body) + len(question) <= max_prompt_len.
            The question is always kept in full.
    """
    tc_raw = task_config['email-raw']
    tc_q   = task_config['email-question']

    ds_raw = load_dataset(path=tc_raw['path'], name=tc_raw['name'], split='train')
    ds_q   = load_dataset(path=tc_q['path'],   name=tc_q['name'],   split='train')

    # Build a lookup: message_id -> {body}
    raw_lookup = {}
    for row in ds_raw:
        raw_lookup[row['message_id']] = row['body']

    # Iterate over email-question and match
    merged = {'message_id': [], 'body': [], 'question': [], 'answer': []}
    for row in ds_q:
        for mid in row['message_ids']:
            if mid in raw_lookup:
                body = raw_lookup[mid]
                question = row['question']
                # Truncate body so that body + question fits within max_prompt_len
                if max_prompt_len is not None:
                    max_body_len = max_prompt_len - len(question)
                    if max_body_len <= 0:
                        # question alone already exceeds the limit; skip this sample
                        continue
                    body = body[:max_body_len]
                merged['message_id'].append(mid)
                merged['body'].append(body)
                merged['question'].append(question)
                merged['answer'].append(row['answer'])
                if len(merged['message_id']) >= limit:
                    break
        if len(merged['message_id']) >= limit:
            break

    # Truncate to exact limit
    for k in merged:
        merged[k] = merged[k][:limit]

    merged_ds = Dataset.from_dict(merged)
    # Create train/validation split (80/20)
    split = merged_ds.train_test_split(test_size=0.2, shuffle=False)
    dataset = DatasetDict({
        'train': split['train'],
        'validation': split['test'],
        'test': split['test'].select([]),
    })
    return dataset


def raw_load(task, max_prompt_len=None):
    tc = task_config[task]

    # Special handling: 'email' is merged from 'email-raw' + 'email-question'
    if task == 'email':
        return process_email(max_prompt_len=max_prompt_len)

    dataset = load_dataset(path=tc['path'], name=tc['name'])
    if 'train' not in dataset:
        raise ValueError("Dataset does not have a 'train' split.")
    if 'limit' in tc:
        dataset['train'] = dataset['train'].select(range(tc['limit']))
    # if 'test' not in dataset:
    #     dataset = dataset['train'].train_test_split(test_size=0.2, shuffle=False)
    # if 'validation' not in dataset:
    #     valid_test_ds = dataset['test'].train_test_split(test_size=0.5, shuffle=False)
    #     dataset['validation'] = valid_test_ds['train']
    #     dataset['test'] = valid_test_ds['test']

    if 'validation' not in dataset:
        if 'test' in dataset:
            dataset['validation'] = dataset['test']
            dataset['test'] = dataset['test'].select([])
        else:
            dataset = dataset['train'].train_test_split(test_size=0.2, shuffle=False)
            dataset['validation'] = dataset['test']
            dataset['test'] = dataset['test'].select([])

    # do some general task information enhancement
    if tc['type'].startswith('clf'):
        if tc['label_column'] is not None:
            feat = dataset['train'].features[tc['label_column']]
            if isinstance(feat, datasets.ClassLabel):
                tc['label_list'] = feat.names
            elif isinstance(feat, datasets.List) and isinstance(feat.feature, datasets.ClassLabel):
                tc['label_list'] = feat.feature.names
            else:
                # might need to collect from dataset, but should be careful about the correspondce between "label text" and "label id"
                # import itertools
                # vals = dataset["train"][tc['label_column']]
                # if isinstance(vals[0], list):
                #     vals = itertools.chain.from_iterable(vals)
                # label_list = sorted(set(vals))
                raise ValueError(f"Not implemented for label feature {feat}")
    return dataset


def load_unified_dataset(task, max_prompt_len=None):
    # will be downloaded to ~/.cache/huggingface/datasets
    dataset = raw_load(task, max_prompt_len=max_prompt_len)
    tc = task_config[task]
    # textify: merge original columns into 'prompt' and 'input'.
    # If tc['prompt'] and tc['input'] are both empty, the dataset already has
    # the right columns — skip this step.
    if tc['prompt'] or tc['input']:
        def textify(example):
            if tc['type'] == 'clf-token':
                example['prompt'] = example[tc['prompt'][0]]
            else:
                example['prompt'] = '\n'.join([example[t] for t in tc['prompt']])
                example['input'] = '\n'.join([example[t] for t in tc['input']])
            return example
        dataset = dataset.map(textify, remove_columns=tc['prompt']+tc['input'])
    dataset = dataset.rename_columns(tc['rename_columns'])
    # have to use `sorted to` ensure it will not result in different fingerprints for later dataset.map, 
    # because `set` have elements in random order.
    removed_columns = sorted(list(set(dataset['train'].column_names) - set(['input', 'prompt', 'labels'])))
    dataset = dataset.remove_columns(removed_columns)
    return dataset


def get_task_info(task):
    info = copy.deepcopy(task_config[task])
    if info['metric'] == 'seqeval':
        assert 'label_list' in info
        info['metric'] = MaskSeqevalMetric(info['label_list'])
    else: 
        info['metric'] = evaluate.load(info['metric'])

    # if task == 'sst2':
    #     info['label_related_words'] = [['Ġpoorly', 'Ġpointless', 'Ġtires', 'Ġunnecessary', 'Ġbadly', 'Ġunimagin', 'thin', 'Ġlousy', 'Ġcrap', 'Ġjunk', 'Ġirritating', 'Ġplotting', 'Ġpreach', 'Ġbother', 'Ġinsult', 'Ġvap', 'Ġsour', 'Ġnowhere', 'Ġsuffers', 'Ġpit', 'Ġclueless', 'Ġdubbed', 'Ġhole', 'Ġunl', 'Ġexploitation', 'Ġhastily', 'Ġcopy', 'Ġlifeless', 'Ġscreaming', 'falls', 'Ġsleep', 'Ġvague', 'Ġdisguise', 'Ġwooden', 'Ġlackluster', 'poor', 'Ġgarbage', 'Ġthinks', 'Ġinsulting', 'Ġital', 'Ġexcruciating', 'Ġappears', 'Ġthrown', 'Ġloads', 'Ġmistake', 'Ġatro', 'Ġpr', 'Ġcob', 'Ġboat', 'Ġobligatory', 'Ġloose', 'Ġradical', 'Ġdrown', 'Ġsluggish', 'Ġredundant', 'Ġpity', 'Ġconco', 'Ġcostly', 'Ġlower', 'Ġrushed', 'Ġlaz', 'Ġquarter', 'Ġtransparent', 'Ġnonsense', 'Ġdisposable', 'Ġmeaningless', 'lost', 'Ġguess', 'Ġheads', 'Ġleak', 'Ġpool', 'Ġidiots', 'Ġexact', 'Ġwear', 'Ġbusy', 'Ġemptiness', 'Ġmil', 'Ġobscure', 'Ġdistant', 'control', 'Ġdisappointment', 'Ġturf', 'Ġsadd', 'Ġsplit', 'Ġstiff', 'ug', 'Ġpub', 'Ġchees', 'worst', 'skip', 'Ġetc', 'Ġruined', 'Ġnonexistent', 'Ġlimitations', 'Ġpopulated', 'Ġhist', 'Ġcage', 'Ġwarriors', 'Ġawkwardly', 'Ġarbitrary'], ['beaut', 'ple', 'Ġplayful', 'Ġbreathtaking', 'eng', 'Ġdetailed', 'Ġtender', 'Ġrive', 'Ġwonderfully', 'Ġdazzling', 'cle', 'Ġrewarding', 'Ġhearts', 'solid', 'Ġunpredictable', 'Ġhopeful', 'Ġupl', 'Ġtears', 'Ġelegant', 'Ġoutstanding', 'powerful', 'Ġvibrant', 'Ġpleasing', 'Ġrelief', 'Ġstartling', 'Ġvividly', 'Ġenjoyed', 'Ġsympathetic', 'Ġwond', 'Ġlocal', 'Ġahead', 'Ġstirring', 'Ġpotent', 'Ġguessing', 'Ġfluid', 'Ġflow', 'Ġhonesty', 'Ġirresistible', 'Ġsublime', 'Ġpolished', 'Ġopenness', 'Ġtechnology', 'Ġproud', 'Ġconstant', 'Ġbehold', 'scale', 'Ġinviting', 'Ġdelivering', 'Ġdawn', 'bring', 'touch', 'Ġlovers', 'Ġimmensely', 'Ġwhims', 'Ġgy', 'Ġsouls', 'Ġdelicious', 'Ġstrikes', 'Ġrapid', 'Ġembraces', 'Ġunderstands', 'Ġballot', 'Ġenduring', 'Ġencouraging', 'Ġrecovery', 'Ġpopular', 'Ġuncommon', 'Ġmiracle', 'Ġgently', 'Ġsly', 'Ġsensitivity', 'Ġforth', 'Ġsisters', 'Ġcompanion', 'Ġdraws', 'Ġwonders', 'Ġprofile', 'wise', 'Ġelegance', 'Ġcontribution', 'Ġexpressive', 'Ġstatus', 'Ġflashes', 'Ġrecommendation', 'Ġformat', 'Ġchord', 'Ġhay', 'Ġenormously', 'nice', 'Ġgrowth', 'Ġgorge', 'Ġsignificance', 'Ġliberating', 'Ġfinely', 'Ġcheek', 'color', 'Ġconfidence', 'Ġclinic', 'Ġsway', 'Ġties']]

    return info