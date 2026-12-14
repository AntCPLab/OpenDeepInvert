from sklearn.feature_extraction.text import TfidfVectorizer
from ...data.glue import load_unified_dataset
from transformers import AutoTokenizer
import torch

from tqdm import tqdm


def simple_tokenizer(text):
    return text.split()

def tokenize_without_subword(tokenizer, text):
    tokenized = tokenizer.tokenize(text)
    subword_ids = tokenizer(*[text], padding=False).word_ids(batch_index=0)
    subword_ids = subword_ids[1:-1]
    words = []
    previous_word_idx = None
    for word, word_idx in  zip(tokenized, subword_ids):
        if word_idx != previous_word_idx:
            words.append(word)
        previous_word_idx = word_idx
    return ' '.join(words)
    

def get_label_related_words(task, tokenizer):
    data = load_unified_dataset(task)['train']

    label_split_data = {}
    if task == 'sst2' or 'agnews':
        probar = tqdm(range(len(data)), desc="Aggregating label-related words...")
        for prompt, label in  zip(data['prompt'], data['labels']):
            if label not in label_split_data:
                label_split_data[label] = ''
            label_split_data[label] = ' '.join([label_split_data[label], tokenize_without_subword(tokenizer, prompt)])
            probar.update(1)

    elif task == 'mrpc':
        for sentence1, sentence2, label in  zip(data['train']['sentence1'], data['train']['sentence2'], data['train']['label']):
            if label not in label_split_data:
                label_split_data[label] = ''
            text = sentence1 + ' ' + sentence2
            label_split_data[label] = ' '.join([label_split_data[label], tokenize_without_subword(text)])
            # label_split_data[label] = ' '.join([label_split_data[label], sentence1, sentence2])

    corpus = []
    for label_id, document in label_split_data.items():    
        corpus.append(document)
    tr_idf_model  = TfidfVectorizer(tokenizer=simple_tokenizer, lowercase=False)
    print("Fitting tf-idf vectorizer...")
    tf_matrix = tr_idf_model.fit_transform(corpus)
    print("Fitting tf-idf vectorizer...done!")
    tf_matrix = torch.tensor(tf_matrix.toarray())

    idf_matrix = torch.log(torch.tensor(tr_idf_model.idf_))
    tf_idf_matrix = tf_matrix * idf_matrix
    topk_word_ids = torch.topk(tf_idf_matrix, k=100)[1]
    topk_word = tr_idf_model.get_feature_names_out()[topk_word_ids]
    return topk_word.tolist()