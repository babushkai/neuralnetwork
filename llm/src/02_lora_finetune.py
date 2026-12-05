#%% md
# Fine-tuning an open LLM with LoRA on Apple Silicon (mlx-lm)

Pretraining (notebook 01) teaches a model language from scratch and needs billions of tokens to produce something useful. **Fine-tuning** starts from a model someone else has already pretrained and instruction-tuned, and adapts it to one task or style with a few thousand examples. On a Mac this is the practical way to get a model that is good at *your* problem.

**LoRA** (Hu et al., 2021, *"LoRA: Low-Rank Adaptation of Large Language Models"*) freezes the pretrained weights $W$ and learns a low-rank update for selected linear layers:

$$W' = W + \tfrac{\alpha}{r} BA, \qquad B \in \mathbb R^{d \times r},\ A \in \mathbb R^{r \times k},\ r \ll \min(d,k)$$

Only $A$ and $B$ are trained, typically well under 1% of the parameters, so the optimiser state is tiny. **QLoRA** (Dettmers et al., 2023) keeps the frozen base model in 4-bit precision, which cuts memory by about 4× more. That is what we do here: the base model is a 4-bit MLX conversion of **Qwen3-4B-Instruct-2507**, and [`mlx-lm`](https://github.com/ml-explore/mlx-lm) does the training.

**The task:** text-to-SQL. Given a `CREATE TABLE` schema and a question in English, write the SQL query. The data is [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) (78k examples, built from WikiSQL and Spider). We measure exact-match accuracy on held-out questions **before and after** fine-tuning, so the effect is a number rather than an impression.

**Using your own data** is covered at the end: write `train.jsonl` and `valid.jsonl` in one of three formats and point `DATA` at the folder.

On an M5 Max with 128 GB, the whole notebook takes about 12 minutes: 8 minutes of training (600 steps, batch 8) plus two evaluations; add the 2.3 GB model download on first run. The same notebook works with larger base models; see the table in *Scaling up*.
#%%
import os, sys, json, random, re, subprocess, time, pathlib
from datasets import load_dataset
from mlx_lm import load, generate

BASE = "mlx-community/Qwen3-4B-Instruct-2507-4bit"   # downloaded from the Hub on first use (~2.3 GB)
DATA = pathlib.Path("data/sql")
ADAPTERS = pathlib.Path("adapters/qwen3-4b-sql")
N_TRAIN, N_VALID, N_TEST = 8000, 200, 200
random.seed(0)
#%% md
## A plain chat template

A model's *chat template* turns a list of messages into the exact token sequence it was trained on. The MLX conversion of this model ships Qwen3's hybrid "thinking" template, which wraps the **last** assistant message in an empty `<think>\n\n</think>` block, while the generation prompt at inference time has no such block. Fine-tuning through that template therefore trains the model on a format it never sees when answering: on a first attempt here, the adapter learned to emit `<think></think>`, the starting loss was inflated (4.5 instead of 2.6), and accuracy fell from 44% to 0%.

The fix is to train, evaluate and serve with one consistent template. We make a local copy of the base model (the weights are symlinked, not copied) whose template is plain ChatML, with no thinking block. Tool-calling support in the original template is dropped; this task does not use it. Whatever model you fine-tune, **print one formatted training example and compare it with the generation prompt** before you train.
#%%
from huggingface_hub import snapshot_download

CHATML = ("{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
          "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}")
src = pathlib.Path(snapshot_download(BASE))
LOCAL = pathlib.Path("models/qwen3-4b-instruct-chatml"); LOCAL.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.name != "chat_template.jinja" and not (LOCAL / f.name).exists():
        (LOCAL / f.name).symlink_to(f.resolve())
_ = (LOCAL / "chat_template.jinja").write_text(CHATML)
#%% md
## Data

Each example becomes a chat conversation: a system instruction, the user's schema and question, and the reference SQL as the assistant's reply. `mlx-lm` applies the model's own chat template, and with `mask_prompt` the loss is computed on the assistant's reply only: the model is not trained to reproduce the schema it is given.

The test set is drawn from the same shuffled pool but never shown during training.
#%%
SYSTEM = "You translate questions into SQL. Use the given table schema. Reply with a single SQL query and nothing else."

def to_chat(r):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema:\n{r['context']}\n\nQuestion: {r['question']}"},
        {"role": "assistant", "content": r["answer"]}]}

ds = load_dataset("b-mc2/sql-create-context", split="train").shuffle(seed=0)
splits = {"train": ds.select(range(N_TRAIN)),
          "valid": ds.select(range(N_TRAIN, N_TRAIN + N_VALID)),
          "test": ds.select(range(N_TRAIN + N_VALID, N_TRAIN + N_VALID + N_TEST))}
DATA.mkdir(parents=True, exist_ok=True)
for name, part in splits.items():
    with open(DATA / f"{name}.jsonl", "w") as f:
        for r in part:
            f.write(json.dumps(to_chat(r)) + "\n")
test = [to_chat(r)["messages"] for r in splits["test"]]
_, tok = load(str(LOCAL), lazy=True)
msgs = to_chat(splits["train"][0])["messages"]
print("training sequence:\n" + tok.apply_chat_template(msgs, tokenize=False))
print("generation prompt ends with:", repr(tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)[-40:]))
#%% md
## Evaluation: exact match

The model's reply is compared with the reference after normalising whitespace, case, quote style and a trailing semicolon. Exact match is strict: a correct query written differently (other aliasing, a redundant clause) counts as wrong, so it understates accuracy. But it is cheap, deterministic, and it moves when the model learns the dataset's conventions, which is what fine-tuning is for. Decoding is greedy.
#%%
def norm(sql):
    sql = sql.strip().strip("`").removeprefix("sql").strip().rstrip(";").replace('"', "'")
    return re.sub(r"\s+", " ", sql).lower()

def evaluate(model, tok, examples, n=N_TEST, show=3):
    hits, t0 = 0, time.time()
    for i, msgs in enumerate(examples[:n]):
        prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
        out = generate(model, tok, prompt, max_tokens=128)
        ok = norm(out) == norm(msgs[-1]["content"])
        hits += ok
        if i < show:
            print(f"Q:    {msgs[1]['content'].split('Question: ')[1]}\nref:  {msgs[-1]['content']}\nmodel:{' ' if ok else ' ✗ '}{out.strip()}\n")
    acc = hits / n
    print(f"exact match {hits}/{n} = {acc:.1%}  ({time.time() - t0:.0f}s)")
    return acc

model, tok = load(str(LOCAL))
acc_base = evaluate(model, tok, test)
del model
#%% md
## Train the LoRA adapter

The training run is the `mlx_lm lora` command with a YAML config, launched as a subprocess so its progress streams into the notebook. Key settings:

- `num_layers: -1` puts adapters in every transformer layer; `rank: 16`, `scale: 20` (the $\alpha/r$ factor).
- `batch_size: 8`, `iters: 600`, learning rate `2e-5` with warm-up and cosine decay: about 0.6 epochs of 8,000 examples. With `scale: 20`, a learning rate of `1e-4` diverged within 60 steps here (validation loss 0.20 → 0.95).
- `grad_checkpoint` trades a little compute for activation memory; with 128 GB it is optional at this size, and needed for long sequences on bigger models.

Adapters are saved to `ADAPTERS` every 200 steps; only the adapter weights (tens of MB) are written, never the base model.
#%%
config = {
    "model": str(LOCAL), "train": True, "data": str(DATA), "adapter_path": str(ADAPTERS),
    "fine_tune_type": "lora", "num_layers": -1, "mask_prompt": True,
    "lora_parameters": {"rank": 16, "scale": 20.0, "dropout": 0.0},
    "batch_size": 8, "iters": 600, "learning_rate": 2e-5,
    "lr_schedule": {"name": "cosine_decay", "arguments": [2e-5, 600, 1e-6], "warmup": 50},
    "max_seq_length": 1024, "grad_checkpoint": True,
    "steps_per_report": 25, "steps_per_eval": 100, "val_batches": 25, "save_every": 200, "seed": 0,
}
cfg_path = DATA / "lora_config.yaml"
cfg_path.write_text(json.dumps(config, indent=1))       # JSON is valid YAML

t0 = time.time()
proc = subprocess.Popen([sys.executable, "-m", "mlx_lm", "lora", "-c", str(cfg_path)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
log = []
for line in proc.stdout:
    line = re.sub(r"\x1b\[[0-9;]*m", "", line)             # strip terminal colours
    log.append(line)
    if line.startswith("Trainable") or re.match(r"\s+\d+\s+(val\s+)?[\d.]+\s", line):
        print(line, end="")
assert proc.wait() == 0, "".join(log[-30:])
print(f"training took {(time.time() - t0) / 60:.1f} min")
#%%
import matplotlib.pyplot as plt
tr = [(int(m[1]), float(m[2])) for m in re.finditer(r"^\s+(\d+)\s+([\d.]+)\s", "".join(log), re.M)]
va = [(int(m[1]), float(m[2])) for m in re.finditer(r"^\s+(\d+)\s+val\s+([\d.]+)", "".join(log), re.M)]
plt.figure(figsize=(6, 3.5))
plt.plot(*zip(*tr), label="train"); plt.plot(*zip(*va), "o-", label="validation")
plt.xlabel("step"); plt.ylabel("loss on assistant tokens"); plt.legend(); plt.title("LoRA fine-tuning"); plt.tight_layout(); plt.show()
#%% md
## After fine-tuning

Load the base model with the adapter applied and run the same test set.
#%%
model, tok = load(str(LOCAL), adapter_path=str(ADAPTERS))
acc_lora = evaluate(model, tok, test)
print(f"\nexact match: base {acc_base:.1%} -> LoRA {acc_lora:.1%}")
#%% md
On the M5 Max this run raised exact match from 44.5% to 80.5% on 200 held-out questions, with 8 minutes of training. The samples above show where the gain comes from. The base model already writes correct SQL for most questions; it loses exact match on the dataset's conventions: single instead of double quotes, numbers quoted as strings, values re-capitalised or trimmed (`'mariners'` for `"@ mariners"`), multi-line formatting, a trailing semicolon. A few hundred LoRA steps teach those conventions. That pattern is typical: fine-tuning is very effective at *format, style and task conventions*, and much less effective at adding knowledge the base model lacks.
#%% md
## Fuse and serve

For deployment, merge the adapter into the base weights to get a standalone model directory. `mlx_lm.server` then exposes it through an OpenAI-compatible HTTP API, and `--export-gguf` (on a `--dequantize`d model) produces a file for llama.cpp or Ollama.
#%%
fused = pathlib.Path("models/qwen3-4b-sql")
subprocess.run([sys.executable, "-m", "mlx_lm", "fuse", "--model", str(LOCAL),
                "--adapter-path", str(ADAPTERS), "--save-path", str(fused)], check=True, capture_output=True)
print("fused model:", fused, f"({sum(p.stat().st_size for p in fused.rglob('*')) / 2**30:.1f} GiB)")
print(f"serve it with:  python -m mlx_lm server --model {fused} --port 8080")
#%% md
## Using your own data

Put `train.jsonl` and `valid.jsonl` (optionally `test.jsonl`) in a folder, set `DATA` to it, and re-run from *Train the LoRA adapter*. Each line is one example in one of these formats:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"prompt": "...", "completion": "..."}
{"text": "plain text for continued pre-training on your own documents"}
```

Rules of thumb:
- **A few hundred to a few thousand** good examples are usually enough for a format or style; quality matters more than quantity.
- Keep `mask_prompt: true` for chat and prompt/completion data. Use the `text` format to adapt the model to a domain's vocabulary (your notes, documentation, a codebase).
- Hold out a test set and measure against the base model *before* training, as above. Without the baseline you cannot tell whether fine-tuning helped.
- If validation loss rises while training loss keeps falling, stop earlier (fewer `iters`) or lower the learning rate.

## Scaling up

With 128 GB of unified memory the M5 Max can hold much larger 4-bit base models for QLoRA; the frozen weights take roughly half a byte per parameter, so a 27B model needs ~15 GB before activations. Only the 4B model was run for this notebook; for the others, expect step time to grow roughly with the number of *active* parameters.

| Base model (4-bit MLX) | Weights on disk |
|---|---|
| Qwen3-4B-Instruct-2507 (default) | 2.3 GB |
| Qwen3-8B | ~4.6 GB |
| Qwen3.6-27B, Qwen3.8-27B | ~15 GB |
| Qwen3.6-35B-A3B (mixture of experts, ~3B active) | ~19 GB |

Change `BASE` to the model's `mlx-community/...` name, check its chat template as above, and if memory runs short reduce `batch_size` and raise `grad_accumulation_steps`.
