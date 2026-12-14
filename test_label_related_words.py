from transformers import AutoTokenizer

from eia.defenses.textobfuscator.tf_idf import get_label_related_words


tok = AutoTokenizer.from_pretrained('roberta-base')
words = get_label_related_words('sst2', tok)
print('sst2: \n', words)

words = get_label_related_words('agnews', tok)
print('agnews: \n', words)