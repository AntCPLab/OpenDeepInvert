

```bash
nohup python your_script.py > log.txt 2>&1 &
```

#### Qwen3.5-27B + Medalpaca
python ./src/eia/defenses/plain/main.py --batch 4 --max_seq_length 512 --task medalpaca --model qwen3.5-27b
python ./src/eia/defenses/obfuslm/main.py --epsilon 1.0 --batch 4 --max_seq_length 512 --task medalpaca --model qwen3.5-27b

python ./src/eia/attacks/omnimatcher/main.py --defense obfuslm-e1.0 --nshadows 7 --unsupervised_ratio 0.5 --sigma 0.2 --mask_prob 0.2 --strong_factor 2 --epoch_len_type labeled --lr 1e-4 --epochs 50 --batch 4 --max_seq_length 512 --task medalpaca --model qwen3.5-27b

#### Qwen3.5-27B + Email
python ./src/eia/defenses/plain/main.py --batch 4 --max_seq_length 512 --task email --model qwen3.5-27b
python ./src/eia/defenses/obfuslm/main.py --epsilon 1.0 --batch 4 --max_seq_length 512 --task email --model qwen3.5-27b

python ./src/eia/attacks/omnimatcher/main.py --defense obfuslm-e1.0 --nshadows 7 --unsupervised_ratio 0.5 --sigma 0.2 --mask_prob 0.2 --strong_factor 2 --epoch_len_type labeled --lr 1e-4 --epochs 50 --batch 4 --max_seq_length 512 --task email --model qwen3.5-27b

python ./src/eia/attacks/omnimatcher/main.py --defense dpnr-e10.0 --nshadows 1 --unsupervised_ratio 0.5 --sigma 0.2 --mask_prob 0.2 --strong_factor 2 --epoch_len_type labeled --lr 1e-4 --epochs 25 --batch 4 --max_seq_length 512 --task email --model qwen3.5-27b --denoise pca384 --warmup_sup_epochs 4


python ./src/eia/attacks/invbert/main_sensitive_eval.py --defense obfuslm-e1.0 --batch 4 --max_seq_length 512 --task email --model qwen3.5-27b --annotated_data ./save/prompts/annotated/email_val_prompts_annotated.jsonl

#### Llama3-8b + medalpaca
python ./src/eia/attacks/omnimatcher/main.py --defense plain --nshadows 1 --unsupervised_ratio 0.5 --sigma 0.2 --mask_prob 0.2 --strong_factor 2 --epoch_len_type labeled --lr 1e-4 --epochs 20 --batch 4 --max_seq_length 512 --task medalpaca --model llama3-8b

python ./src/eia/attacks/invbert/main_sensitive_eval.py --defense obfuslm-e1.0 --batch 4 --max_seq_length 512 --task medalpaca --model llama3-8b --annotated_data ./save/prompts/annotated/medalpaca_val_prompts_annotated.jsonl

python ./src/eia/attacks/omnimatcher/main_sensitive_eval.py --defense obfuslm-e1.0 --batch 4 --max_seq_length 512 --task medalpaca --model llama3-8b --annotated_data ./save/prompts/annotated/medalpaca_val_prompts_annotated.jsonl




#### Llama3-8b + Email
python ./src/eia/defenses/plain/main.py --batch 4 --max_seq_length 512 --task email --model llama3-8b
python ./src/eia/defenses/obfuslm/main.py --epsilon 1.0 --batch 4 --max_seq_length 512 --task email --model llama3-8b

python ./src/eia/attacks/invbert/main.py --defense obfuslm-e1.0 --batch 4 --max_seq_length 512 --task email --model llama3-8b

python ./src/eia/attacks/omnimatcher/main.py --defense obfuslm-e1.0 --nshadows 7 --unsupervised_ratio 0.5 --sigma 0.2 --mask_prob 0.2 --strong_factor 2 --epoch_len_type labeled --lr 1e-4 --epochs 50 --batch 4 --max_seq_length 512 --task email --model llama3-8b

python -m eia.attacks.pia.main --defense obfuslm-e1.0 --model llama3-8b --task email --attack_type tbs --batch 4 --max_seq_length 512 --num_steps 2000

python ./src/eia/attacks/invbert/main_sensitive_eval.py --defense obfuslm-e1.0 --batch 4 --max_seq_length 512 --task email --model llama3-8b --annotated_data ./save/prompts/annotated/email_val_prompts_annotated.jsonl

python ./src/eia/attacks/omnimatcher/main_sensitive_eval.py --defense obfuslm-e1.0 --batch 4 --max_seq_length 512 --task email --model llama3-8b --annotated_data ./save/prompts/annotated/email_val_prompts_annotated.jsonl

#### BERT + sst2

python -m eia.attacks.pia.main --defense plain --model bert --task sst2 --attack_type er --num_steps 2000

#### Roberta + sst2

python -m eia.attacks.pia.main --defense dpnr-e15.0 --model roberta --task sst2 --attack_type tbs --num_steps 2000

python ./src/eia/attacks/omnimatcher/main.py --defense obfuslm-e0.1 --task sst2 --model roberta --nshadows 7 --unsupervised_ratio 0.5 --sigma 0.2 --mask_prob 0.2 --strong_factor 1.5 --epoch_len_type labeled --lr 1e-4 --epochs 50 --batch 64 --max_seq_length 128 --unlabeled testn --unlabeled_test_n 50

#### Roberta + conll2003
python ./src/eia/attacks/omnimatcher/main_eval.py --defense dpnr-e15.0 --model roberta --task conll2003

python -m eia.attacks.pia.main --defense dpnr-e15.0 --model roberta --task conll2003 --attack_type tbs --num_steps 2000