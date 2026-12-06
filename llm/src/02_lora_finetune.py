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
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"            # keep download bars out of the saved notebook
import datasets; datasets.disable_progress_bars()
from datasets import load_dataset
from mlx_lm import load, generate
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, HTML
import html as htmllib
import matplotlib.ticker as mticker
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})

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
How long are the examples? Prompts (system message, schema and question) are far longer than the answers, which is why `mask_prompt` matters: without it most of the loss would be spent on re-predicting the schema.
#%%
sample = [to_chat(r)["messages"] for r in splits["train"].select(range(2000))]
p_len = [len(tok.apply_chat_template(m[:-1], add_generation_prompt=True)) for m in sample]
a_len = [len(tok.encode(m[-1]["content"])) for m in sample]
fig, ax = plt.subplots(figsize=(8, 3))
bins = np.arange(0, max(p_len) + 10, 4)
ax.hist(p_len, bins=bins, alpha=0.7, label=f"prompt (median {np.median(p_len):.0f})")
ax.hist(a_len, bins=bins, alpha=0.7, label=f"answer, trained on (median {np.median(a_len):.0f})")
ax.set_xlabel("tokens"); ax.set_ylabel("examples"); ax.set_title(f"Token lengths, {len(sample):,} training examples"); ax.legend()
plt.tight_layout(); plt.show()
#%% md
## Evaluation: exact match

The model's reply is compared with the reference after normalising whitespace, case, quote style and a trailing semicolon. Exact match is strict: a correct query written differently (other aliasing, a redundant clause) counts as wrong, so it understates accuracy. But it is cheap, deterministic, and it moves when the model learns the dataset's conventions, which is what fine-tuning is for. Decoding is greedy.
#%%
def norm(sql):
    sql = sql.strip().strip("`").removeprefix("sql").strip().rstrip(";").replace('"', "'")
    return re.sub(r"\s+", " ", sql).lower()

def evaluate(model, tok, examples, n=N_TEST):
    """Greedy answers for the first n examples; returns a list of (correct, answer)."""
    res, t0 = [], time.time()
    for msgs in examples[:n]:
        prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
        out = generate(model, tok, prompt, max_tokens=128).strip()
        res.append((norm(out) == norm(msgs[-1]["content"]), out))
    print(f"exact match {sum(r[0] for r in res)}/{n} = {np.mean([r[0] for r in res]):.1%}  ({time.time() - t0:.0f}s)")
    return res

model, tok = load(str(LOCAL))
res_base = evaluate(model, tok, test); acc_base = np.mean([r[0] for r in res_base])
del model
#%% md
## Train the LoRA adapter

Training runs in this notebook's process through `mlx-lm`'s own training loop (`mlx_lm.lora.train_model`, the function behind the `mlx_lm lora` command), with a callback that receives the loss, learning rate, throughput and memory at every report. The same `config` saved as YAML runs unchanged from a terminal: `python -m mlx_lm lora -c data/sql/lora_config.yaml`. Key settings:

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
_ = cfg_path.write_text(json.dumps(config, indent=1))   # JSON is valid YAML
#%% md
The dashboard redraws at every report (every 25 steps) and validation (every 100): training and validation loss, the learning rate the optimiser actually used, throughput, and peak memory.
#%%
import io, types, contextlib
import mlx.core as mx
from mlx_lm import lora as lora_cli
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import load_dataset as load_sft_dataset
from mlx_lm import cli_ui

def lora_dashboard(tr, va, elapsed):
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    it = lambda rows: [r["iteration"] for r in rows]
    if tr: ax[0].plot(it(tr), [r["train_loss"] for r in tr], "o-", ms=3, label="train")
    if va: ax[0].plot(it(va), [r["val_loss"] for r in va], "s-", color="tab:red", ms=4, label="validation")
    ax[0].set_yscale("log"); ax[0].set_title("Loss on answer tokens (log)")
    ax[0].yaxis.set_major_locator(mticker.FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 3])); ax[0].yaxis.set_major_formatter(mticker.FormatStrFormatter("%g")); ax[0].yaxis.set_minor_formatter(mticker.NullFormatter())
    if tr or va: ax[0].legend(fontsize=8)
    if tr: ax[1].plot(it(tr), [r["learning_rate"] for r in tr], "o-", ms=3, color="tab:purple")
    ax[1].set_title("Learning rate"); ax[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    if tr: ax[2].plot(it(tr), [r["tokens_per_second"] for r in tr], "o-", ms=3, color="tab:orange")
    ax[2].set_ylim(bottom=0); ax[2].set_title("Throughput (tokens/s)")
    if tr: ax[3].plot(it(tr), [r["peak_memory"] for r in tr], "o-", ms=3, color="tab:gray")
    ax[3].set_ylim(bottom=0); ax[3].set_title("Peak memory (GB)")
    for a in ax: a.set_xlim(0, config["iters"]); a.set_xlabel("step")
    fig.suptitle(f"LoRA on {BASE.split('/')[-1]} · {elapsed / 60:.1f} min elapsed", fontsize=11)
    plt.tight_layout(); plt.close(fig)
    return fig

class LiveDashboard(TrainingCallback):
    def __init__(self):
        self.tr, self.va, self.t0 = [], [], time.time()
        self.handle = display(lora_dashboard([], [], 0), display_id=True)
    def on_train_loss_report(self, info):
        self.tr.append(info); self.handle.update(lora_dashboard(self.tr, self.va, time.time() - self.t0))
    def on_val_loss_report(self, info):
        self.va.append(info); self.handle.update(lora_dashboard(self.tr, self.va, time.time() - self.t0))

args = vars(lora_cli.build_parser().parse_args([]))          # the command's defaults, then our config on top
args.update(config)
for k, v in lora_cli.CONFIG_DEFAULTS.items():
    if args.get(k) is None: args[k] = v
args = types.SimpleNamespace(**args)

np.random.seed(args.seed)
model, tok = load(str(LOCAL))
train_set, valid_set, _ = load_sft_dataset(args, tok)
live = LiveDashboard()
console = cli_ui.make_console()                              # mlx-lm's shared terminal display: silence it,
console.quiet, console.is_jupyter, console.file = True, False, io.StringIO()   # the dashboard replaces it
with contextlib.redirect_stdout(io.StringIO()):
    lora_cli.train_model(args, model, train_set, valid_set, live)
tr, va = live.tr, live.va
print(f"training took {(time.time() - live.t0) / 60:.1f} min; final train loss {tr[-1]['train_loss']:.3f}, "
      f"validation loss {va[-1]['val_loss']:.3f}; peak memory {tr[-1]['peak_memory']:.1f} GB")
del model; mx.clear_cache()
#%% md
## After fine-tuning

Load the base model with the adapter applied and run the same test set.
#%%
model, tok = load(str(LOCAL), adapter_path=str(ADAPTERS))
res_lora = evaluate(model, tok, test); acc_lora = np.mean([r[0] for r in res_lora])
print(f"\nexact match: base {acc_base:.1%} -> LoRA {acc_lora:.1%}")
#%% md
### Before vs. after

Left: accuracy. Middle: what happened to each test question: fixed by fine-tuning, broken by it, or unchanged. Right: *why* the wrong answers are wrong. An answer that becomes correct once all quote marks are removed differs only in quoting (`week = '13'` for `week = 13`, single vs. double quotes); everything else is a substantive difference (a value, column, condition or the query's shape).
#%%
b_ok = np.array([r[0] for r in res_base]); l_ok = np.array([r[0] for r in res_lora])
def kind(ans, ref):
    if norm(ans) == norm(ref): return "correct"
    return "quoting only" if norm(ans).replace("'", "") == norm(ref).replace("'", "") else "substantive"
refs = [m[-1]["content"] for m in test[:N_TEST]]
kinds = {name: [kind(r[1], ref) for r, ref in zip(res, refs)] for name, res in [("base", res_base), ("LoRA", res_lora)]}

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1, 1.1, 1.3]})
bars = ax[0].bar(["base", "LoRA"], [acc_base * 100, acc_lora * 100], color=["tab:gray", "tab:green"])
ax[0].bar_label(bars, fmt="%.1f%%"); ax[0].set_ylim(0, 100); ax[0].set_ylabel("exact match (%)"); ax[0].set_title(f"{N_TEST} held-out questions")
m = np.array([[np.sum(b_ok & l_ok), np.sum(b_ok & ~l_ok)], [np.sum(~b_ok & l_ok), np.sum(~b_ok & ~l_ok)]])
ax[1].imshow(m, cmap="Greens"); ax[1].grid(False)
for (i, j), v in np.ndenumerate(m):
    ax[1].text(j, i, f"{v}\n{['both right', 'broken', 'fixed', 'both wrong'][2 * i + j]}", ha="center", va="center", fontsize=10)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["LoRA right", "LoRA wrong"]); ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["base right", "base wrong"])
ax[1].set_title("Per-question outcome")
cats, cols = ["correct", "quoting only", "substantive"], ["tab:green", "tab:orange", "tab:red"]
left = np.zeros(2)
for c, col in zip(cats, cols):
    v = np.array([kinds["base"].count(c), kinds["LoRA"].count(c)])
    ax[2].barh(["base", "LoRA"], v, left=left, color=col, label=c); left += v
ax[2].invert_yaxis(); ax[2].set_xlabel("questions"); ax[2].set_title("Kind of answer"); ax[2].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()
#%% md
A sample of questions side by side, with the reference, the base model's answer and the fine-tuned model's answer (green: exact match).
#%%
def cell(t, ok):
    return f"<td style='text-align:left;font-family:monospace;font-size:11px;padding:4px;background:{'#e6f4e6' if ok else '#fbe9e9'}'>{htmllib.escape(t).replace(chr(10), '<br>')}</td>"
order = [i for i in range(N_TEST) if not b_ok[i] and l_ok[i]][:4] + [i for i in range(N_TEST) if b_ok[i] and l_ok[i]][:2] + [i for i in range(N_TEST) if not l_ok[i]][:3]
rows = "".join(f"<tr><td style='text-align:left;font-size:12px;padding:4px;max-width:260px'>{htmllib.escape(test[i][1]['content'].split('Question: ')[1])}</td>"
               f"<td style='text-align:left;font-family:monospace;font-size:11px;padding:4px'>{htmllib.escape(refs[i])}</td>{cell(res_base[i][1], b_ok[i])}{cell(res_lora[i][1], l_ok[i])}</tr>" for i in order)
display(HTML(f"<table><tr><th>question</th><th>reference</th><th>base</th><th>LoRA</th></tr>{rows}</table>"))
#%% md
On the M5 Max this run raised exact match from 44.5% to 80.5% on 200 held-out questions, with 8 minutes of training and 5.1 GB peak memory: 75 questions fixed, 3 broken, 36 wrong both times. The charts and the table above show where the gain comes from. The base model already writes correct SQL for most questions; it loses exact match on the dataset's conventions: single instead of double quotes, numbers quoted as strings, values re-capitalised or trimmed (`'mariners'` for `"@ mariners"`), multi-line formatting, a trailing semicolon. A few hundred LoRA steps teach those conventions. That pattern is typical: fine-tuning is very effective at *format, style and task conventions*, and much less effective at adding knowledge the base model lacks.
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
