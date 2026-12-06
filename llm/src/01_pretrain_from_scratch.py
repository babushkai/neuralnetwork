#%% md
# Pretraining a GPT from scratch on Apple Silicon (MLX)

This notebook trains a decoder-only language model from random weights on one Mac, using [MLX](https://github.com/ml-explore/mlx), Apple's array framework for the unified-memory GPU. It is the scaled-up companion to the toy GPT in notebook 44: a real dataset, a subword tokenizer, a modern (Llama-style) architecture, and a training loop with a learning-rate schedule, gradient clipping, evaluation and checkpoints.

**Defaults.** About 124M parameters (85M excluding the embedding table) (12 layers, width 768), trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li, 2023), a corpus of short children's stories written by GPT-3.5/4. TinyStories was built so that small models can learn grammatical, mostly coherent English; on a generic web corpus a model this size, trained this briefly, produces fluent-looking nonsense. Change `CFG` below to scale the run up or down, or to switch to FineWeb-Edu.

**Hardware.** Written for an M5 Max with 128 GB of unified memory. The default run takes `TIME_BUDGET_MIN` minutes of training; checkpoints let you stop and resume. For runs of many hours, export the notebook to a script (`jupyter nbconvert --to script`) and run it under `caffeinate -i` so the Mac does not sleep.

| Component | Choice | Why |
|---|---|---|
| Tokenizer | GPT-2 BPE (tiktoken, 50,257 tokens) | Standard, fast, no training needed |
| Normalisation | RMSNorm, pre-norm | Cheaper than LayerNorm, stable for deep stacks |
| Positions | Rotary embeddings (RoPE) | Relative positions, no learned table |
| MLP | SwiGLU | Better loss per FLOP than GELU MLPs |
| Attention | `mx.fast.scaled_dot_product_attention`, causal | Fused Metal kernel |
| Optimiser | AdamW, linear warm-up, cosine decay, clip 1.0 | The usual recipe |
#%%
import os, time, math, json, pathlib
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"            # keep download bars out of the saved notebook
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import tiktoken
import matplotlib.pyplot as plt
from IPython.display import display, HTML
import html as htmllib
import matplotlib.ticker as mticker

def nice_log_y(ax, ticks=(0.1, 0.2, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 11)):
    """Log-scale y axis labelled with plain numbers."""
    ax.set_yscale("log"); ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g")); ax.yaxis.set_minor_formatter(mticker.NullFormatter())
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})

info = mx.device_info()
print(f"device: {info['device_name']}, memory {info['memory_size'] / 2**30:.0f} GiB, "
      f"recommended working set {info['max_recommended_working_set_size'] / 2**30:.0f} GiB")
#%% md
## Configuration

Everything that sets the size and length of the run is here. A few reference points on the M5 Max (measured with this notebook, bf16 compute):

- `d=768, n_layer=12` (124M parameters, tied embeddings): about **41k tokens/s**, 35 GiB peak memory. 30 minutes ≈ 75M tokens.
- `d=1024, n_layer=24` (~355M): about **7k tokens/s**, 62 GiB. Give it a day and the FineWeb-Edu dataset.
- The same 124M model with float32 compute instead of bf16: 28k tokens/s.
- Chinchilla's rule of thumb is about 20 training tokens per parameter for a compute-optimal run: ~2.5B tokens for the default model, about 17 hours here. A 30-minute run sees far fewer, which is enough on TinyStories but not on web text.
#%%
CFG = dict(
    dataset="tinystories",      # "tinystories" or "fineweb-edu"
    max_train_tokens=500_000_000,  # stop tokenising after this many (TinyStories has ~470M)
    ctx=512,                    # context length
    d=768, n_layer=12, n_head=12,
    batch_size=32,              # sequences per micro-batch
    grad_accum=2,               # micro-batches per optimiser step -> 32*2*512 = 32k tokens/step
    lr=6e-4, min_lr=6e-5, warmup=500, weight_decay=0.1,
    max_steps=20_000,           # the cosine schedule's length; the time budget usually ends training first
    eval_every=250, eval_batches=20,
    seed=0,
)
TIME_BUDGET_MIN = float(os.environ.get("TIME_BUDGET_MIN", 30))   # minutes of training in this session
DATA_DIR = pathlib.Path("data"); DATA_DIR.mkdir(exist_ok=True)
CKPT_DIR = pathlib.Path("checkpoints") / f"gpt_{CFG['dataset']}_{CFG['d']}x{CFG['n_layer']}"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
mx.random.seed(CFG["seed"]); np.random.seed(CFG["seed"])
#%% md
## Data: download, tokenise once, memory-map

The text is tokenised once with GPT-2's BPE and stored as a flat `uint16` array on disk (the vocabulary fits in 16 bits). Training samples random windows of `ctx + 1` tokens from that array; documents are separated by the end-of-text token, so the model learns where a story ends.

The first run downloads TinyStories (~1 GB of Parquet) through 🤗 `datasets` and tokenises it with all CPU cores: 474M tokens in about a minute on the M5 Max, plus download time. Later runs reuse `data/*.bin`.
#%%
from datasets import load_dataset, disable_progress_bars
disable_progress_bars()

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token

def build_bin(split, path, limit):
    """Tokenise one split into a uint16 .bin file (skipped if it already exists)."""
    if path.exists():
        return
    if CFG["dataset"] == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split=split)
        texts = (r["text"] for r in ds)
    else:  # FineWeb-Edu, 10B-token sample, streamed; we hold out the first 2,000 docs for validation
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        it = (r["text"] for r in ds)
        texts = (t for i, t in enumerate(it) if (i < 2000) == (split == "validation"))
    t0, n, chunk = time.time(), 0, []
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        def flush(chunk):
            ids = enc.encode_ordinary_batch(chunk, num_threads=os.cpu_count())
            arr = np.fromiter((t for doc in ids for t in (*doc, EOT)), dtype=np.uint16)
            f.write(arr.tobytes()); return len(arr)
        for t in texts:
            chunk.append(t)
            if len(chunk) == 4096:
                n += flush(chunk); chunk = []
                if n >= limit: break
        if chunk and n < limit:
            n += flush(chunk)
    tmp.rename(path)
    print(f"{path.name}: {n / 1e6:.1f}M tokens in {time.time() - t0:.0f}s")

train_bin = DATA_DIR / f"{CFG['dataset']}_train.bin"
val_bin = DATA_DIR / f"{CFG['dataset']}_val.bin"
build_bin("validation", val_bin, 5_000_000)
build_bin("train", train_bin, CFG["max_train_tokens"])
train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
print(f"train {len(train_data) / 1e6:.0f}M tokens, val {len(val_data) / 1e6:.1f}M tokens")
print("sample:", enc.decode(train_data[:80].tolist()))
#%%
def get_batch(data, B, T):
    """B random windows of T+1 tokens: inputs are the first T, targets the last T."""
    ix = np.random.randint(0, len(data) - T - 1, size=B)
    x = np.stack([data[i:i + T + 1] for i in ix]).astype(np.int32)
    return mx.array(x[:, :-1]), mx.array(x[:, 1:])
#%% md
How long are the documents? Each story is a run of tokens between two end-of-text markers. With `ctx=512` most whole stories fit in one training window, so the model regularly sees a story from its first word to its end, and learns to stop.
#%%
ends = np.flatnonzero(np.asarray(val_data) == EOT)
lengths = np.diff(np.concatenate([[-1], ends])) - 1
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(lengths, bins=np.arange(0, 1000, 10), color="tab:blue", alpha=0.8)
ax.axvline(CFG["ctx"], color="tab:red", ls="--", label=f"context length ({CFG['ctx']})")
ax.axvline(np.median(lengths), color="k", ls=":", label=f"median ({np.median(lengths):.0f})")
ax.set_xlabel("story length (tokens)"); ax.set_ylabel("stories"); ax.set_title(f"{len(lengths):,} validation stories: {np.mean(lengths <= CFG['ctx']):.0%} fit in one window")
ax.legend(); plt.tight_layout(); plt.show()
#%% md
## Model

A Llama-style decoder: token embedding → `n_layer` × (RMSNorm → causal attention with RoPE → residual; RMSNorm → SwiGLU MLP → residual) → RMSNorm → output projection tied to the embedding. The SwiGLU hidden width is 8/3·d rounded to a multiple of 64, which keeps its parameter count equal to a 4·d GELU MLP. Output projections of each residual branch are initialised with a smaller standard deviation (scaled by 1/√(2·n_layer)), as in GPT-2, so the residual stream does not grow with depth at initialisation.
#%%
class Attention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head, self.hd = n_head, d // n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rope = nn.RoPE(self.hd, base=10000)

    def __call__(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        q, k, v = (t.reshape(B, T, self.n_head, self.hd).transpose(0, 2, 1, 3) for t in (q, k, v))
        offset = 0
        if cache is not None and cache[0] is not None:
            offset = cache[0].shape[2]
        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if cache is not None and cache[0] is not None:
            k, v = mx.concatenate([cache[0], k], axis=2), mx.concatenate([cache[1], v], axis=2)
        mask = "causal" if T > 1 else None
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5, mask=mask)
        return self.out(y.transpose(0, 2, 1, 3).reshape(B, T, D)), (k, v)

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        h = 64 * math.ceil(8 * d / 3 / 64)
        self.gate, self.up, self.down = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)
    def __call__(self, x):
        return self.down(nn.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn, self.mlp = Attention(d, n_head), MLP(d)
    def __call__(self, x, cache=None):
        a, cache = self.attn(self.n1(x), cache)
        x = x + a
        return x + self.mlp(self.n2(x)), cache

class GPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = [Block(d, n_head) for _ in range(n_layer)]
        self.norm = nn.RMSNorm(d)
        std, out_std = 0.02, 0.02 / math.sqrt(2 * n_layer)
        self.emb.weight = mx.random.normal(self.emb.weight.shape) * std
        for b in self.blocks:
            for lin, s in [(b.attn.qkv, std), (b.attn.out, out_std), (b.mlp.gate, std), (b.mlp.up, std), (b.mlp.down, out_std)]:
                lin.weight = mx.random.normal(lin.weight.shape) * s

    def __call__(self, idx, caches=None):
        x = self.emb(idx)
        new = []
        for i, b in enumerate(self.blocks):
            x, c = b(x, None if caches is None else caches[i])
            new.append(c)
        return self.emb.as_linear(self.norm(x)), new          # weight tying

model = GPT(enc.n_vocab, CFG["d"], CFG["n_layer"], CFG["n_head"])
n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
n_emb = model.emb.weight.size
print(f"{n_params / 1e6:.1f}M parameters ({(n_params - n_emb) / 1e6:.1f}M excluding the embedding)")

groups = {"embedding (tied output)": 0, "attention": 0, "MLP (SwiGLU)": 0, "norms": 0}
for name, v in tree_flatten(model.parameters()):
    key = "embedding (tied output)" if name.startswith("emb") else "attention" if ".attn." in name else "MLP (SwiGLU)" if ".mlp." in name else "norms"
    groups[key] += v.size
fig, ax = plt.subplots(figsize=(8, 2.2))
left = 0
for (k, v), c in zip(groups.items(), ["tab:gray", "tab:blue", "tab:orange", "tab:green"]):
    ax.barh(0, v / 1e6, left=left, color=c, label=f"{k}: {v / 1e6:.1f}M" if v > 1e5 else f"{k}: {v / 1e3:.0f}k")
    left += v / 1e6
ax.set_yticks([]); ax.set_xlabel("parameters (millions)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=False, fontsize=8); ax.grid(False)
ax.set_title("Where the parameters are", pad=30)
plt.tight_layout(); plt.show()
#%% md
## Training step

Weights and optimiser state stay in float32; the forward and backward passes run in bfloat16 (the model is cast to bf16 on the fly inside the loss), which raises throughput by about 1.5× over float32 on the M5 Max (measured above). The loss is computed in float32. `mx.compile` fuses the step into one graph. Gradients from `grad_accum` micro-batches are averaged before each AdamW update.
#%%
def loss_fn(model, x, y):
    logits, _ = model(x)
    return nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")

def bf16_loss(params, x, y):
    model.update(tree_map(lambda p: p.astype(mx.bfloat16), params))
    return loss_fn(model, x, y)

schedule = optim.join_schedules(
    [optim.linear_schedule(0.0, CFG["lr"], CFG["warmup"]),
     optim.cosine_decay(CFG["lr"], CFG["max_steps"] - CFG["warmup"], end=CFG["min_lr"])],
    [CFG["warmup"]])
optimizer = optim.AdamW(learning_rate=schedule, betas=[0.9, 0.95], eps=1e-8, weight_decay=CFG["weight_decay"])

steps = np.arange(0, CFG["max_steps"], 10)
est_steps = int(TIME_BUDGET_MIN * 60 * 41_000 / (CFG["batch_size"] * CFG["grad_accum"] * CFG["ctx"]))
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.plot(steps, [schedule(mx.array(int(s))).item() for s in steps], color="tab:purple")
ax.axvspan(0, est_steps, color="tab:orange", alpha=0.15, label=f"≈ steps in {TIME_BUDGET_MIN:.0f} min on an M5 Max (41k tok/s)")
ax.set_xlabel("step"); ax.set_ylabel("learning rate"); ax.set_title("Warm-up + cosine schedule"); ax.legend()
plt.tight_layout(); plt.show()

master = model.parameters()                                    # float32 master weights
grad_fn = mx.value_and_grad(bf16_loss)

@mx.compile
def micro_step(params, x, y):
    return grad_fn(params, x, y)

def train_step(master, accum):
    loss_sum, grads_sum = 0.0, None
    for _ in range(accum):
        x, y = get_batch(train_data, CFG["batch_size"], CFG["ctx"])
        loss, g = micro_step(master, x, y)
        g = tree_map(lambda a: a.astype(mx.float32), g)
        grads_sum = g if grads_sum is None else tree_map(mx.add, grads_sum, g)
        loss_sum = loss_sum + loss
    grads = tree_map(lambda a: a / accum, grads_sum)
    grads, gnorm = optim.clip_grad_norm(grads, 1.0)
    master = optimizer.apply_gradients(grads, master)
    return master, loss_sum / accum, gnorm

def evaluate(master, n_batches):
    model.update(tree_map(lambda p: p.astype(mx.bfloat16), master))
    tot = 0.0
    for _ in range(n_batches):
        x, y = get_batch(val_data, CFG["batch_size"], CFG["ctx"])
        tot += loss_fn(model, x, y).item()
    return tot / n_batches
#%% md
## Checkpoints

A checkpoint holds the float32 weights, the optimiser state, the step count and the loss history, so a later session (or a crash) resumes exactly where training stopped. Run the training cell again to continue for another `TIME_BUDGET_MIN` minutes.
#%%
def save_ckpt(master, step, history):
    mx.save_safetensors(str(CKPT_DIR / "model.safetensors"), dict(tree_flatten(master)))
    mx.save_safetensors(str(CKPT_DIR / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
    (CKPT_DIR / "state.json").write_text(json.dumps({"step": step, "history": history, "cfg": CFG}))

def load_ckpt():
    from mlx.utils import tree_unflatten
    if not (CKPT_DIR / "state.json").exists():
        return None
    st = json.loads((CKPT_DIR / "state.json").read_text())
    w = tree_unflatten(list(mx.load(str(CKPT_DIR / "model.safetensors")).items()))
    optimizer.init(w)
    optimizer.state = tree_unflatten(list(mx.load(str(CKPT_DIR / "optimizer.safetensors")).items()))
    return w, st["step"], st["history"]

resumed = load_ckpt()
if resumed:
    master, step, history = resumed
    for k in ("samples", "s_step", "s_loss", "s_lr", "s_gnorm"):
        history.setdefault(k, [])                              # checkpoints from older versions of this notebook
    print(f"resumed from step {step}")
else:
    step, history = 0, {"step": [], "train": [], "val": [], "tok_per_s": [], "samples": [],
                        "s_step": [], "s_loss": [], "s_lr": [], "s_gnorm": []}   # s_*: every optimiser step
    optimizer.init(master)
#%% md
## Sampling

Generation with a key–value cache: the prompt is processed once, then each new token attends to the cached keys and values instead of recomputing the whole sequence. Temperature and top-k sampling. Defined before training so the dashboard can show what the model writes as it learns.
#%%
def generate(prompt, max_new=200, temperature=0.8, top_k=50):
    model.update(tree_map(lambda p: p.astype(mx.bfloat16), master))
    ids = enc.encode_ordinary(prompt)
    x = mx.array([ids]); caches = [None] * len(model.blocks); out = []
    for _ in range(max_new):
        logits, caches = model(x, caches)
        logits = logits[:, -1, :].astype(mx.float32) / temperature
        kth = mx.sort(logits, axis=-1)[:, -top_k][:, None]
        logits = mx.where(logits < kth, -float("inf"), logits)
        nxt = mx.random.categorical(logits).item()
        if nxt == EOT:
            break
        out.append(nxt); x = mx.array([[nxt]])
    return prompt + enc.decode(out)

#%% md
## Train

Runs until `TIME_BUDGET_MIN` minutes have passed or `max_steps` is reached, evaluating at steps 1, 50, 100 and then every `eval_every` steps, and saving a checkpoint at each evaluation.

The dashboard below redraws at every evaluation: training loss (every step, and its moving average) against validation loss; the learning rate; the gradient norm before clipping; throughput. Under it, a log of what the model writes from the same prompt as training goes on: babble, then words, then sentences, then stories.
#%%
def smooth(y, k=50):
    y = np.asarray(y, dtype=float)
    if len(y) < k: return y
    c = np.cumsum(np.insert(y, 0, 0)); out = (c[k:] - c[:-k]) / k
    return np.concatenate([np.full(k - 1, np.nan), out])

def dashboard(h):
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.5))
    a = ax[0, 0]
    a.plot(h["s_step"], h["s_loss"], color="tab:blue", alpha=0.2, lw=0.6, label="train (per step)")
    a.plot(h["s_step"], smooth(h["s_loss"]), color="tab:blue", lw=1.5, label="train (50-step mean)")
    a.plot(h["step"], h["val"], "o-", color="tab:red", ms=3, label="validation")
    nice_log_y(a); a.set_ylabel("cross-entropy (nats/token, log scale)"); a.set_title("Loss"); a.legend(fontsize=8)
    if h["val"]: a.annotate(f"{h['val'][-1]:.3f}", (h["step"][-1], h["val"][-1]), textcoords="offset points", xytext=(-10, 8), color="tab:red", fontsize=9)
    ax[0, 1].plot(h["s_step"], h["s_lr"], color="tab:purple"); ax[0, 1].set_title("Learning rate"); ax[0, 1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax[1, 0].plot(h["s_step"], h["s_gnorm"], color="tab:green", alpha=0.3, lw=0.6); ax[1, 0].plot(h["s_step"], smooth(h["s_gnorm"]), color="tab:green")
    ax[1, 0].axhline(1.0, color="k", ls="--", lw=0.8, label="clip threshold"); nice_log_y(ax[1, 0], (0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 20)); ax[1, 0].set_title("Gradient norm (before clipping)"); ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(h["step"][1:], [t / 1e3 for t in h["tok_per_s"][1:]], "o-", color="tab:orange", ms=3)
    ax[1, 1].set_ylim(bottom=0); ax[1, 1].set_title("Throughput (thousand tokens/s)")
    for a in ax[1]: a.set_xlabel("step")
    tok_seen = (h["step"][-1] if h["step"] else 0) * tokens_per_step
    fig.suptitle(f"step {h['step'][-1] if h['step'] else 0:,} · {tok_seen / 1e6:.0f}M tokens · peak memory {mx.get_peak_memory() / 2**30:.1f} GiB", fontsize=11)
    plt.tight_layout(); plt.close(fig)
    return fig

def samples_html(h):
    rows = "".join(f"<tr><td style='text-align:right;padding:2px 8px;color:#888'>{st:,}</td><td style='text-align:right;padding:2px 8px'>{v:.2f}</td>"
                   f"<td style='text-align:left;padding:2px 8px'>{htmllib.escape(t)}</td></tr>" for st, v, t in h["samples"])
    return HTML(f"<table style='font-size:12px;font-family:monospace'><tr><th>step</th><th>val loss</th><th style='text-align:left'>sample from “{SAMPLE_PROMPT}”</th></tr>{rows}</table>")

SAMPLE_PROMPT = "Once upon a time"
tokens_per_step = CFG["batch_size"] * CFG["grad_accum"] * CFG["ctx"]
dash = display(dashboard(history), display_id=True)
table = display(samples_html(history), display_id=True)
t_start = time.time(); t_last = t_start; tok_since = 0
while step < CFG["max_steps"] and time.time() - t_start < TIME_BUDGET_MIN * 60:
    lr = optimizer.learning_rate.item()
    master, loss, gnorm = train_step(master, CFG["grad_accum"])
    mx.eval(master, optimizer.state, loss)
    step += 1; tok_since += tokens_per_step
    for k, v in zip(("s_step", "s_loss", "s_lr", "s_gnorm"), (step, loss.item(), lr, gnorm.item())):
        history[k].append(v)
    if step % CFG["eval_every"] == 0 or step in (1, 50, 100):
        now = time.time(); tps = tok_since / (now - t_last)
        val = evaluate(master, CFG["eval_batches"])
        tr = float(np.mean(history["s_loss"][-min(step, CFG["eval_every"]):]))
        for k, v in zip(("step", "train", "val", "tok_per_s"), (step, tr, val, tps)):
            history[k].append(v)
        history["samples"].append((step, val, generate(SAMPLE_PROMPT, max_new=40)[len(SAMPLE_PROMPT):].replace("\n", " ")))
        dash.update(dashboard(history)); table.update(samples_html(history))
        save_ckpt(master, step, history)
        t_last, tok_since = time.time(), 0                     # exclude eval/plotting time from throughput
save_ckpt(master, step, history)
dash.update(dashboard(history))
print(f"stopped at step {step}: {step * tokens_per_step / 1e6:.0f}M tokens seen, final validation loss {history['val'][-1]:.3f}")
#%% md
## Samples

Three prompts, 200 new tokens each, temperature 0.8, top-k 50.
#%%
for p in ["Once upon a time, there was a little dog named", "Lily wanted to go to the park, but", "The sun was"]:
    print(generate(p)); print("-" * 80)
#%% md
## Looking inside the trained model

Four views of what the model has learned. All use the validation set or fresh prompts, never training text.
#%% md
### Loss by position in the context window

Average loss of the prediction at each position, over many random validation windows. Early in a window the model knows little about the story (who the characters are, what is happening); later tokens can be predicted from the context, so loss falls with position. That drop is the model *using* its context: a model that ignored it would give a flat line.
#%%
model.update(tree_map(lambda p: p.astype(mx.bfloat16), master))
per_pos = np.zeros(CFG["ctx"]); n_win = 0
for _ in range(40):
    x, y = get_batch(val_data, CFG["batch_size"], CFG["ctx"])
    logits, _ = model(x)
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")
    per_pos += np.array(ce.sum(axis=0)); n_win += x.shape[0]
per_pos /= n_win
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(np.arange(1, CFG["ctx"] + 1), per_pos, color="tab:blue", alpha=0.35, lw=0.8)
ax.plot(np.arange(1, CFG["ctx"] + 1), smooth(per_pos, 16), color="tab:blue")
ax.set_xscale("log"); ax.set_xlabel("position in window (tokens of context + 1, log scale)"); ax.set_ylabel("loss (nats/token)")
ax.set_title(f"Loss falls from {per_pos[0]:.2f} at position 1 to {per_pos[-64:].mean():.2f} over the last 64 positions")
plt.tight_layout(); plt.show()
#%% md
### Where the model is surprised

A validation story with each token shaded by the model's loss on it: white is predicted confidently, deep red is a surprise. Hover over a token to see its probability. Function words and the continuation of a name are easy; new names, numbers and plot turns are where the information is.
#%%
def surprise_html(ids):
    x = mx.array([ids[:-1]]); y = mx.array([ids[1:]])
    logits, _ = model(x)
    ce = np.array(nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")[0])
    spans = [f"<span style='color:#888'>{htmllib.escape(enc.decode([ids[0]]))}</span>"]
    for t, l in zip(ids[1:], ce):
        a = min(l / 8, 1.0)
        spans.append(f"<span title='p = {np.exp(-l):.3f}' style='background:rgba(220,40,40,{a:.2f});border-radius:2px'>"
                     f"{htmllib.escape(enc.decode([t])).replace(chr(10), '<br>')}</span>")
    return (f"<div style='font-family:Georgia,serif;font-size:14px;line-height:1.7;max-width:820px'>{''.join(spans)}</div>"
            f"<div style='font-size:12px;color:#666;margin-top:6px'>mean loss {ce.mean():.2f} nats/token · shading saturates at 8 nats (p ≈ 0.0003)</div>")

start = int(ends[100]) + 1                                     # a story boundary in the validation set
story = np.asarray(val_data[start:start + 160]).astype(int).tolist()
story = story[:story.index(EOT)] if EOT in story else story
display(HTML(surprise_html(story)))
#%% md
### What comes next?

The model's probability distribution over the next token for a few prompts. A good language model is sharply confident where the continuation is forced by grammar or the story, and spread out where several continuations are reasonable.
#%%
prompts = ["Once upon a time, there was a little", "Tom and Sue went to the", "She was very sad because her", "The cat said, \""]
fig, axes = plt.subplots(1, len(prompts), figsize=(14, 3.6))
for a, pr in zip(axes, prompts):
    logits, _ = model(mx.array([enc.encode_ordinary(pr)]))
    probs = np.array(mx.softmax(logits[0, -1].astype(mx.float32)))
    top = np.argsort(probs)[::-1][:10]
    a.barh(range(10)[::-1], probs[top], color="tab:blue")
    a.set_yticks(range(10)[::-1]); a.set_yticklabels([repr(enc.decode([int(t)])) for t in top], fontsize=8)
    a.set_xlim(0, 1); a.set_title(f"“…{pr[-22:]}”", fontsize=9); a.set_xlabel("probability")
plt.tight_layout(); plt.show()
#%% md
### Attention patterns

The causal attention weights of individual heads on one sentence: row *i* shows where the token at position *i* looks. Heads specialise without being told to. Common patterns in trained models: attending to the **previous token**, to the **first token** (an "attention sink" used when nothing else is relevant), and to **earlier mentions of the same entity**, which is how a name introduced at the start of a story is carried forward.
#%%
def attention_maps(ids, layer):
    """Attention probabilities (heads, T, T) of one layer, recomputed explicitly (the training path uses a fused kernel)."""
    x = model.emb(mx.array([ids]))
    for b in model.blocks[:layer]:
        x, _ = b(x)
    att = model.blocks[layer].attn
    q, k, _ = mx.split(att.qkv(model.blocks[layer].n1(x)), 3, axis=-1)
    T = len(ids)
    q, k = (t.reshape(1, T, att.n_head, att.hd).transpose(0, 2, 1, 3) for t in (q, k))
    q, k = att.rope(q), att.rope(k)
    s = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)) * att.hd ** -0.5
    s = mx.where(mx.tril(mx.ones((T, T))) > 0, s, -float("inf"))
    return np.array(mx.softmax(s, axis=-1)[0])

sent = "Lily had a red ball. She played with the ball in the park. Then Lily gave the ball to"
ids = enc.encode_ordinary(sent); labels = [enc.decode([t]) for t in ids]
L = len(model.blocks)
picks = [(0, h) for h in range(2)] + [(L // 2, h) for h in range(3)] + [(L - 1, h) for h in range(3)]
maps = {l: attention_maps(ids, l) for l in {l for l, _ in picks}}
fig, axes = plt.subplots(2, 4, figsize=(15, 8))
for a, (l, h) in zip(axes.flat, picks):
    a.imshow(maps[l][h], cmap="Blues", vmin=0, vmax=1)
    a.set_title(f"layer {l}, head {h}", fontsize=9); a.grid(False)
    a.set_xticks(range(len(ids))); a.set_xticklabels(labels, rotation=90, fontsize=6)
    a.set_yticks(range(len(ids))); a.set_yticklabels(labels, fontsize=6)
plt.suptitle("Attention weights (row = query token, column = key token)"); plt.tight_layout(); plt.show()
#%% md
## Result

In the default 30-minute run on the M5 Max (2,241 steps, 73M tokens at a steady 41k tokens/s, 35 GiB peak), validation loss fell from 10.97 (uniform over 50k tokens) to 1.61 nats/token. The sample log under the dashboard shows the stages: random tokens at step 1, fragments of dialogue at step 50, "there was a little girl named Lily" by step 100, and coherent story openings from step 500 on. The final samples are grammatical stories with dialogue and a moral; the logic still slips (Spot's friend is "a nice dog named Spot"; lightning "is melting"). Training had not converged: validation loss was still falling by about 0.03–0.05 per 250 steps, with the learning rate still near its peak.

The analysis plots show the model using its context (loss falls from 3.99 nats at the first position of a window to 1.54 over the last 64), confident predictions where the story constrains the next word (*"there was a little"* → *girl* 69%, *boy* 19%), and attention heads that specialise: several attend to the previous token or the first token, and in the last layers, *gave* and *to* attend back to *Lily* and *ball*.

## What to try next

- **Let the learning rate decay.** The cosine schedule spans `max_steps=20000`, so a 30-minute run stops while the learning rate is still near its peak. For a single run of known length, set `max_steps` to the steps that fit your budget (about 74 per minute at the default size) so the schedule anneals; a decayed learning rate usually lowers the final loss noticeably.
- **Train longer.** Re-run the training cell; it resumes from the checkpoint. Validation loss on TinyStories keeps falling for several hours at this size.
- **Scale the model.** Set `d=1024, n_layer=24, n_head=16`; a new checkpoint directory is used automatically. Memory is rarely the limit with 128 GB; time is. If memory does run short, lower `batch_size` and raise `grad_accum` (same tokens per step).
- **Real web text.** Set `dataset="fineweb-edu"` and `max_train_tokens` to a few billion. Tokenising streams from the Hub; budget disk at 2 bytes per token.
- **Fine-tune instead.** For a useful assistant, adapting an existing open model is far cheaper than pretraining: see `02_lora_finetune.ipynb`.
