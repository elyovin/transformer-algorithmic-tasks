# transformer-algorithmic-tasks

Branch for hypothesis: **K-only attention is sufficient for retrieval, but insufficient for content transformation.**

Working branch created for this experiment:

```bash
git switch polina/k-only-attention-hypothesis
```

## 1. Motivation

This branch extends the original addition-only repository into a small controlled benchmark for comparing three decoder-only Transformer attention regimes:

- `full`: standard learnable `W_q`, `W_k`, `W_v`
- `k_only_identity`: only `W_k` is learnable; `W_q` and `W_v` are fixed identity-style projections
- `k_only_random`: only `W_k` is learnable; `W_q` and `W_v` are frozen random projections

The design is motivated by work showing that reducing the number of key/value heads can preserve a large fraction of performance in some settings:

- Noam Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (arXiv 2019): <https://arxiv.org/abs/1911.02150>
- Joshua Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (EMNLP 2023): <https://aclanthology.org/2023.emnlp-main.298/>

Those papers motivate the idea that the addressing part of attention can often be compressed. This branch tests a stronger hypothesis in a controlled synthetic setting: if attention is used mainly for retrieval, learning `W_k` may be enough; if the task requires transforming or reorganizing content, fixing `W_q` and `W_v` should hurt much more.

## 2. What exactly is being tested

The code compares the same small decoder-only Transformer across four tasks:

### Retrieval-style tasks

- `kv_retrieval`
  - Input is a list of key-value pairs and a query key.
  - The model must output the value associated with that key.
  - Example pattern: `3 : a , 8 : d , 1 : c ? 8 = d <eos>`

- `index_retrieval`
  - Input is a short sequence and an index.
  - The model must output the item stored at that position.
  - Example pattern: `7 , 1 , 4 , 9 @ 2 = 4 <eos>`

### Transformation-style tasks

- `addition`
  - Reversed-digit addition from the original branch.
  - Example pattern: `2 9 3 8 5 + 8 1 9 4 7 = 0 1 3 3 3 1 <eos>`

- `sorting`
  - Input is an unsorted digit list.
  - The model must output the sorted list.
  - Example pattern: `3 , 1 , 4 , 2 = 1 , 2 , 3 , 4 <eos>`

### Core experimental logic

The hypothesis is not tested by changing dataset size, optimizer, or model width between variants. Instead, for a fixed task and fixed training protocol, we only change the attention regime:

- `full` should be the dense baseline.
- `k_only_identity` should remain competitive on retrieval tasks if the main burden is learning a useful addressing map through keys.
- `k_only_random` is a stricter stress test. If it still works on retrieval, that is stronger support for the hypothesis.
- Both K-only variants should degrade more sharply on `addition` and `sorting`, where the model must transform, compose, or iteratively manipulate content rather than just point to stored content.

## 3. Install

The repo uses `uv` and Python 3.11.

```bash
uv sync
uv run pre-commit install   # optional
```

## 4. Recommended default setting

By default this branch uses:

- `model.pe_variant=nope`
- `model.attention_mode=full`
- `task=addition`

This is intentional. Positional encoding is an orthogonal variable from the K-only hypothesis. The cleanest first comparison is to keep positional encoding fixed and compare only `full` vs K-only attention modes. You can still override `model.pe_variant=absolute` or `model.pe_variant=rope` if you want a larger grid.

## 5. Training a single run

Example: train the dense baseline for KV retrieval.

```bash
uv run python train.py   task=kv_retrieval   model.pe_variant=nope   model.attention_mode=full   writer.run_name=kv_retrieval_full_nope
```

Example: train the K-only identity variant for sorting.

```bash
uv run python train.py   task=sorting   model.pe_variant=nope   model.attention_mode=k_only_identity   writer.run_name=sorting_k_only_identity_nope
```

### Important training note

For a clean comparison, always keep the following identical across variants for the same task:

- random seed
- optimizer and LR schedule
- model size
- number of epochs / steps
- train length range

Only `model.attention_mode` should differ inside a task-specific ablation.

## 6. Running the full hypothesis suite

To run the full default grid:

```bash
bash scripts/train_k_only_suite.sh
```

This launches the following combinations:

- tasks: `kv_retrieval`, `index_retrieval`, `addition`, `sorting`
- attention modes: `full`, `k_only_identity`, `k_only_random`
- positional encoding: `nope`

The default run names are:

- `kv_retrieval_full_nope`
- `kv_retrieval_k_only_identity_nope`
- `kv_retrieval_k_only_random_nope`
- `index_retrieval_full_nope`
- `index_retrieval_k_only_identity_nope`
- `index_retrieval_k_only_random_nope`
- `addition_full_nope`
- `addition_k_only_identity_nope`
- `addition_k_only_random_nope`
- `sorting_full_nope`
- `sorting_k_only_identity_nope`
- `sorting_k_only_random_nope`

Checkpoints are saved under:

```text
saved/<run_name>/model_best.pth
```

If you want a different positional encoding for the entire suite, set an environment variable before launching:

```bash
PE_VARIANT=rope bash scripts/train_k_only_suite.sh
```

You can also forward Hydra overrides through the script, for example:

```bash
bash scripts/train_k_only_suite.sh trainer.n_epochs=10 trainer.epoch_len=150 trainer.seed=7
```

## 7. Evaluating a single checkpoint

Example: evaluate the KV retrieval dense baseline at OOD length 8.

```bash
uv run python inference.py   task=kv_retrieval   model.pe_variant=nope   model.attention_mode=full   inferencer.from_pretrained=saved/kv_retrieval_full_nope/model_best.pth   inferencer.eval_length=8
```

Example: evaluate the K-only random addition model at OOD length 7.

```bash
uv run python inference.py   task=addition   model.pe_variant=nope   model.attention_mode=k_only_random   inferencer.from_pretrained=saved/addition_k_only_random_nope/model_best.pth   inferencer.eval_length=7
```

The script prints:

- task name
- attention mode
- PE variant
- exact-match accuracy at the selected length
- a few decoded examples

## 8. Evaluating the full suite and producing summary files

After training, run:

```bash
uv run python scripts/evaluate_k_only_suite.py --pe-variant nope
```

This script loads all default checkpoints it can find and writes:

- `reports/k_only_suite_nope.csv`
- `reports/k_only_suite_nope.md`

### What the CSV contains

Each row contains:

- `task`
- `group` (`retrieval` or `transformation`)
- `attention_mode`
- `pe_variant`
- `length`
- `accuracy`
- `is_ood`


## 9. Length ranges used by default

Training lengths:

- `addition`: 1-5
- `kv_retrieval`: 2-5
- `index_retrieval`: 2-5
- `sorting`: 2-5

Default evaluation sweeps:

- `addition`: 1-10
- `kv_retrieval`: 2-10
- `index_retrieval`: 2-10
- `sorting`: 2-9

Interpretation:

- lengths inside the training range test in-distribution fitting
- lengths above the training range test generalization

## 10. What each file now does

- `src/datasets/tasks.py`
  - defines the four synthetic tasks
- `src/datasets/algorithmic_dataset.py`
  - generates fresh train samples and deterministic eval samples on the fly
- `src/model/transformer.py`
  - contains the new `attention_mode` switch
- `src/evaluation/length_generalization.py`
  - generic autoregressive exact-match evaluation across tasks
- `scripts/train_k_only_suite.sh`
  - launches the default grid of training runs
- `scripts/evaluate_k_only_suite.py`
  - loads checkpoints, sweeps lengths, and writes CSV/Markdown summaries

## 11. Tests

Run the test suite with:

```bash
uv run pytest -q
```

The tests cover:

- addition format compatibility
- KV retrieval target correctness
- index retrieval target correctness
- sorting target correctness
- answer-only loss masking
- forward pass shape across all PE/attention variants
- reduced trainable parameter count for K-only models
