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
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import tiktoken
import matplotlib.pyplot as plt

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
from datasets import load_dataset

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
    print(f"resumed from step {step}")
else:
    step, history = 0, {"step": [], "train": [], "val": [], "tok_per_s": []}
    optimizer.init(master)
#%% md
## Train

Runs until `TIME_BUDGET_MIN` minutes have passed or `max_steps` is reached, evaluating every `eval_every` steps and saving a checkpoint at each evaluation.
#%%
tokens_per_step = CFG["batch_size"] * CFG["grad_accum"] * CFG["ctx"]
t_start = time.time(); t_last = t_start; tok_since = 0; train_losses = []
while step < CFG["max_steps"] and time.time() - t_start < TIME_BUDGET_MIN * 60:
    master, loss, gnorm = train_step(master, CFG["grad_accum"])
    mx.eval(master, optimizer.state, loss)
    step += 1; tok_since += tokens_per_step; train_losses.append(loss.item())
    if step % CFG["eval_every"] == 0 or step == 1:
        now = time.time(); tps = tok_since / (now - t_last); t_last, tok_since = now, 0
        val = evaluate(master, CFG["eval_batches"])
        tr = float(np.mean(train_losses[-CFG["eval_every"]:]))
        for k, v in zip(("step", "train", "val", "tok_per_s"), (step, tr, val, tps)):
            history[k].append(v)
        print(f"step {step:6d} | train {tr:.3f} | val {val:.3f} | lr {optimizer.learning_rate.item():.2e} "
              f"| |g| {gnorm.item():.2f} | {tps / 1e3:.0f}k tok/s | peak mem {mx.get_peak_memory() / 2**30:.1f} GiB")
        save_ckpt(master, step, history)
save_ckpt(master, step, history)
print(f"stopped at step {step}: {step * tokens_per_step / 1e6:.0f}M tokens seen in total")
#%%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(history["step"], history["train"], label="train"); ax[0].plot(history["step"], history["val"], label="validation")
ax[0].set_xlabel("step"); ax[0].set_ylabel("cross-entropy (nats/token)"); ax[0].set_ylim(top=min(6, max(history["val"]))); ax[0].legend(); ax[0].set_title("Loss")
ax[1].plot(history["step"][1:], [t / 1e3 for t in history["tok_per_s"][1:]]); ax[1].set_xlabel("step"); ax[1].set_ylabel("thousand tokens / s"); ax[1].set_title("Throughput")
plt.tight_layout(); plt.show()
#%% md
## Sample

Generation with a key–value cache: the prompt is processed once, then each new token attends to the cached keys and values instead of recomputing the whole sequence. Temperature and top-k sampling.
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

for p in ["Once upon a time, there was a little dog named", "Lily wanted to go to the park, but", "The sun was"]:
    print(generate(p)); print("-" * 80)
#%% md
## Result

In the default 30-minute run on the M5 Max (2,221 steps, 73M tokens at 41k tokens/s, 35 GiB peak), validation loss fell from 10.97 (uniform over 50k tokens) to 1.63 nats/token. The samples are grammatical, mostly coherent short stories with recurring characters and dialogue; the plot logic still slips (Tim is "happy to be on the ground" while climbing a tree). Training had not converged: loss was still dropping by ~0.04 per 250 steps.

## What to try next

- **Let the learning rate decay.** The cosine schedule spans `max_steps=20000`, so a 30-minute run stops while the learning rate is still near its peak. For a single run of known length, set `max_steps` to the steps that fit your budget (about 74 per minute at the default size) so the schedule anneals; a decayed learning rate usually lowers the final loss noticeably.
- **Train longer.** Re-run the training cell; it resumes from the checkpoint. Validation loss on TinyStories keeps falling for several hours at this size.
- **Scale the model.** Set `d=1024, n_layer=24, n_head=16`; a new checkpoint directory is used automatically. Memory is rarely the limit with 128 GB; time is. If memory does run short, lower `batch_size` and raise `grad_accum` (same tokens per step).
- **Real web text.** Set `dataset="fineweb-edu"` and `max_train_tokens` to a few billion. Tokenising streams from the Hub; budget disk at 2 bytes per token.
- **Fine-tune instead.** For a useful assistant, adapting an existing open model is far cheaper than pretraining: see `02_lora_finetune.ipynb`.
