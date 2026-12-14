import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

raw_dataset = load_dataset("glue", "sst2")
train_ds = raw_dataset["train"].select(range(128))

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_fn(examples):
    return tokenizer(
        examples["sentence"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

tokenized_ds = train_ds.map(tokenize_fn, batched=True)
tokenized_ds.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"],
)

dataloader = DataLoader(tokenized_ds, batch_size=8, shuffle=False)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    dtype=torch.float32,
    device_map="auto",
)

model.train()

# from accelerate import Accelerator
# acc = Accelerator()
# model, dataloader = acc.prepare(model, dataloader, device_placement=[False, False])

for batch in dataloader:
    # keys: input_ids, attention_mask, label
    labels = batch.pop("label") 
    batch['labels'] = labels
    input("Press to continue...")

    outputs = model(**batch)   
    logits = outputs.logits      # (batch_size, num_labels)

    print(logits.shape)
    break