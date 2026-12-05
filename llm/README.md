# Training LLMs on a Mac (MLX)

Two notebooks that train language models on Apple Silicon with [MLX](https://github.com/ml-explore/mlx). Unlike the history notebooks in `../notebooks/`, which run small experiments on any laptop, these are sized for a Mac with a lot of unified memory (written and timed on an M5 Max with 128 GB), and they produce models you can keep.

| Notebook | What it does | Default run time (M5 Max) |
|---|---|---|
| [01 Pretrain from scratch](01_pretrain_from_scratch.ipynb) | A 124M-parameter Llama-style GPT (RoPE, RMSNorm, SwiGLU) trained from random weights on TinyStories: bf16 compute, AdamW with cosine schedule, checkpoints, resume, KV-cache sampling | 30 min of training (adjustable), plus about 2 min to download and tokenize the data |
| [02 LoRA fine-tune](02_lora_finetune.ipynb) | QLoRA fine-tune of Qwen3-4B-Instruct (4-bit) on text-to-SQL with `mlx-lm`; exact match 44.5% → 80.5% on held-out questions; a chat-template pitfall and its fix; fuse and serve; how to use your own data | about 12 min (8 min of training), plus a 2.3 GB model download |

## Setup

MLX needs Apple Silicon and Python 3.10+ (the macOS system Python is 3.9, so use [uv](https://docs.astral.sh/uv/) or Homebrew Python):

```bash
cd llm
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab
```

Downloads (datasets, base models) go to the Hugging Face cache in `~/.cache/huggingface`. Tokenized data, checkpoints, adapters and fused models are written to `data/`, `checkpoints/`, `adapters/` and `models/` in this folder, which git ignores.

## Long runs

Notebook kernels die with the browser tab or when the Mac sleeps. For runs of hours:

```bash
TIME_BUDGET_MIN=600 caffeinate -i jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 01_pretrain_from_scratch.ipynb
```

`TIME_BUDGET_MIN` sets the training time of notebook 01. Training resumes from the last checkpoint, so you can stop and restart freely.

## Editing

The notebooks are generated from `src/*.py` (the same `#%% md` / `#%%` cell format as `../nb_src/`). Edit the source, then run `python build.py <name>`; outputs of unchanged cells are kept.
