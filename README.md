# DeepInvert

This is the source code for our paper in Usenix Security 2027, named ***DeepInvert: Semi-Supervised Embedding Inversion Against Obfuscated Language Models***.

## What's in this repository

DeepInvert studies embedding inversion against *obfuscated* language models.
Before a model is exposed to downstream use, its owner applies some obfuscation —
token-level substitution, vocabulary permutation with clustered linear mixing, or
noise added to the internal representations — so that an adversary who intercepts
an intermediate representation does not observe plaintext tokens. This repository
is a single harness for the whole pipeline:

1. **Defenses** — every obfuscation is a `Defense` subclass that obfuscates a
   (possibly LoRA-tuned) model, saves it, and afterwards evaluates what the
   obfuscation cost in task utility.
2. **Attacks** — an attack loads a saved defense by its run name, trains an
   inversion model on the intercepted representation, and reports recovery
   quality (token-level top-k accuracy, and text similarity for full-prompt
   reconstruction).
3. **Evaluation** — utility and privacy are produced by the same code path, so a
   defense is always reported on both axes with identical labels and metrics.

Implemented defenses: `plain` (no obfuscation, the utility upper bound),
`obfuslm` / `obfuslmp`, `santext`, `custext`, `sentinellms`, `textobfuscator`,
`dpnr`, `dpforward`, `datamix`, `cape`. Implemented attacks: `invbert` (the
supervised baseline), `knn`, `pia`, and `omnimatcher` (DeepInvert,
semi-supervised).

Tasks: `sst2` and `agnews` (sentence classification), `conll2003` (token
classification), `medalpaca`, `alpaca` and `email` (generation), `wiki` (an extra
unlabeled corpus for out-of-domain experiments). Model keys are registered in
`src/eia/model_mapping.py`; `requirements.txt` pins the tested library versions,
and `python -m pip install -e .` installs the `eia` package itself.

## Layout

```
src/eia/
  defenses/         one package per defense, entry point defenses/<name>/main.py
  attacks/          one package per attack,   entry point attacks/<name>/main.py
  data/             dataset definitions, prompt templating and tokenization
  utils/            project manager (run dirs, checkpoints), CTE, tokenizer helpers
  model_mapping.py  short model keys -> HuggingFace ids
scripts/            standalone diagnostics
```

## Runs and checkpoints

Every run lives in `save/models/{app_name}-{model}-{task}/`, and configurations of
the same defense are kept apart by *branches* inside that directory (a shadow
instance, or an attack's hyperparameter string). A defense names its `app_name`
after its own settings — `obfuslm-e0.1` is ObfusLM with ε = 0.1 — and attacks
receive exactly that string through `--defense`; that is how an attack locates a
saved defense without being told its architecture. For defenses that randomize
per instance, `--shadow N` trains the N-th shadow of the same configuration, which
is the auxiliary source the semi-supervised attacks consume.

## Quick start

```
# Install as a local editable package
python -m pip install -e .

# Run defense ObfusLM
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1 --shadow 1
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1 --shadow 2
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1 --shadow 3
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1 --shadow 4
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1 --shadow 5
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1 --shadow 6
python ./src/eia/defenses/obfuslm/main.py --epsilon 0.1 --shadow 7

# Run attack InvBert
nohup python ./src/eia/attacks/invbert/main.py --defense obfuslm-e0.1 > log-obfuslm-e0.1-invbert.log 2>&1 &

# Run attack DeepInvert
nohup python ./src/eia/attacks/omnimatcher/main.py --defense obfuslm-e0.1 --nshadows 7 --unsupervised_ratio 0.5 --sigma 0.2 --mask_prob 0.2 --strong_factor 2 --epoch_len_type labeled --lr 1e-4 --epochs 50 --batch 64 > log-obfuslm-e0.1-deepinvert.log 2>&1 &
```
