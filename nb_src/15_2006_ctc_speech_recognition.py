#%% md
# 2006 — Connectionist Temporal Classification (CTC)

**Paper:** Alex Graves, Santiago Fernández, Faustino Gomez & Jürgen Schmidhuber, *"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks"*, ICML (2006). Used with deep bidirectional LSTMs for speech recognition by Graves, Mohamed & Hinton (2013), and in Baidu's Deep Speech (2014) and Deep Speech 2 (2015).

**The problem.** A speech recogniser hears a few hundred frames of audio and must output a few dozen symbols. The training data says *which* symbols were spoken, not *when*. A recurrent network trained with framewise cross-entropy needs a label for every frame, so the standard recipe of the time was a hybrid: a hidden Markov model segmented the audio, and the network only classified frames inside that segmentation.

**CTC removes the segmentation.** The network outputs, at every frame, a distribution over the symbols plus an extra **blank** symbol "–". A frame-level path $\pi$ is read out by a collapsing map $\mathcal B$: merge repeated symbols, then delete blanks, e.g. $\mathcal B(\texttt{aa–ab––b}) = \texttt{aabb}$ and $\mathcal B(\texttt{aaab}) = \texttt{ab}$: a repeated label survives only if a blank separates its copies. The probability of a label sequence $y$ sums over every path that collapses to it:
$$p(y\mid x) = \sum_{\pi \in \mathcal B^{-1}(y)} \prod_{t=1}^{T} p_t(\pi_t \mid x), \qquad \mathcal L_{CTC} = -\log p(y \mid x)$$

The sum has exponentially many terms but a dynamic program (the CTC forward algorithm, like the HMM forward algorithm) computes it in $O(T \cdot |y|)$. The loss is differentiable, so the network learns the alignment by itself.

**Data:** synthetic "speech". Eight phonemes, each a fixed spectral envelope over 20 frequency bins; utterances of 3–8 phonemes at a random speaking rate, with an energy dip at each phoneme onset, optional pauses, coarticulation (smoothing across neighbouring frames), random loudness and noise. Repeated phonemes ("a a") are common, as in real speech ("bookkeeper"). The generator knows the true frame alignment, which lets us compare CTC against a network trained *with* the alignment.
#%% md
![Diagram: Connectionist temporal classification (Graves et al., 2006)](https://raw.githubusercontent.com/babushkai/neuralnetwork/main/assets/diagrams/15_2006_ctc_speech_recognition.png)
#%%
{{SETUP}}
device = torch.device("cpu")      # a small recurrent net on short sequences: the CPU is faster than a GPU here
torch.set_num_threads(4)
#%%
P, NF = 8, 20                                   # phonemes (labels 1..8; label 0 is the CTC blank), frequency bins
rng0 = np.random.default_rng(0); fbin = np.arange(NF)
TEMPLATES = np.zeros((P + 1, NF))               # row 0: silence
for p in range(1, P + 1):
    f1, f2 = rng0.uniform(1, 8), rng0.uniform(9, 19)          # two "formants" per phoneme
    TEMPLATES[p] = np.exp(-(fbin - f1) ** 2 / 3) + 0.8 * np.exp(-(fbin - f2) ** 2 / 4)

def utterance(rng):
    """Spectrogram (T, NF), label sequence (L,), and the true frame alignment (T,) with 0 for silence."""
    L = int(rng.integers(3, 9)); labels = rng.integers(1, P + 1, L)
    for i in range(1, L):
        if rng.random() < 0.15: labels[i] = labels[i - 1]       # repeated phonemes
    rate, frames, align = rng.uniform(0.7, 1.4), [], []
    if rng.random() < 0.5: frames += [TEMPLATES[0]] * int(rng.integers(1, 4)); align += [0] * len(frames)
    for l in labels:
        d = max(2, int(round(rng.integers(3, 8) * rate)))
        env = 0.55 + 0.45 * np.sin(np.linspace(0.3, np.pi - 0.3, d))   # energy dips at each phoneme boundary
        frames += list(TEMPLATES[l] * env[:, None]); align += [int(l)] * d
        if rng.random() < 0.3:
            s = int(rng.integers(1, 4)); frames += [TEMPLATES[0]] * s; align += [0] * s
    X = np.array(frames)
    X = 0.25 * np.roll(X, 1, 0) + 0.5 * X + 0.25 * np.roll(X, -1, 0)            # coarticulation
    X = X * rng.uniform(0.7, 1.3) + rng.normal(0, 0.2, X.shape)
    return X.astype(np.float32), labels, np.array(align)

def batch(n, rng):
    us = [utterance(rng) for _ in range(n)]
    T = max(len(u[0]) for u in us); Lmax = max(len(u[1]) for u in us)
    X, Y, A = np.zeros((n, T, NF), np.float32), np.zeros((n, Lmax), np.int64), np.zeros((n, T), np.int64)
    for i, (x, y, a) in enumerate(us): X[i, :len(x)] = x; Y[i, :len(y)] = y; A[i, :len(a)] = a
    lens = torch.tensor([len(u[0]) for u in us]); ylens = torch.tensor([len(u[1]) for u in us])
    return torch.tensor(X), torch.tensor(Y), lens, ylens, torch.tensor(A), [list(u[1]) for u in us]

x, y, a = utterance(np.random.default_rng(1))
fig, ax = plt.subplots(figsize=(12, 3))
ax.imshow(x.T, aspect="auto", origin="lower", cmap="magma"); ax.set(xlabel="frame", ylabel="frequency bin")
ax.set_title(f"one utterance: labels {list(y)} ({len(x)} frames; white text: the true alignment, unknown to CTC)")
for t in range(len(a)):
    if t == 0 or a[t] != a[t - 1]: ax.text(t, NF - 2, str(a[t]) if a[t] else "·", color="w", fontsize=8)
plt.show()
#%% md
## The CTC forward algorithm, from scratch
Insert blanks around every label: $y' = (–, y_1, –, y_2, …, y_L, –)$, length $2L+1$. Let $\alpha_t(s)$ be the total probability of all path prefixes of length $t$ that are at position $s$ of $y'$. A path may stay on the same symbol, move to the next one, or **skip a blank**, but only between two *different* labels (skipping the blank between "a" and "a" would merge them into one "a"):
$$\alpha_t(s) = \big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + [\,y'_s \ne – \text{ and } y'_s \ne y'_{s-2}\,]\ \alpha_{t-1}(s-2)\big)\ p_t(y'_s)$$
and $p(y\mid x) = \alpha_T(2L+1) + \alpha_T(2L)$: a path must end on the last label or the blank after it. Everything is done in log space, batched, with padding.
#%%
NEG = -1e30

def ctc_nll(log_probs, targets, in_lens, tgt_lens, blank=0):
    """-log p(y|x) per sequence. log_probs: (T, B, C) log-softmax outputs; targets: (B, Lmax) padded."""
    T, B, C = log_probs.shape
    S = 2 * targets.shape[1] + 1
    ext = torch.full((B, S), blank, dtype=torch.long, device=log_probs.device); ext[:, 1::2] = targets
    skip = torch.zeros(B, S, dtype=torch.bool, device=log_probs.device)
    skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    pad1, pad2 = torch.full((B, 1), NEG, device=log_probs.device), torch.full((B, 2), NEG, device=log_probs.device)
    emit = log_probs.gather(2, ext[None].expand(T, B, S))                     # (T, B, S): log p_t(y'_s)
    alpha = torch.full((B, S), NEG, device=log_probs.device)
    alpha[:, :2] = emit[0, :, :2]
    for t in range(1, T):
        stay, step = alpha, torch.cat([pad1, alpha[:, :-1]], 1)
        jump = torch.where(skip, torch.cat([pad2, alpha[:, :-2]], 1), torch.full_like(alpha, NEG))
        new = torch.logsumexp(torch.stack([stay, step, jump]), 0) + emit[t]
        alpha = torch.where((t < in_lens.to(alpha.device))[:, None], new, alpha)   # finished sequences stop
    end = 2 * tgt_lens.to(alpha.device)[:, None]
    return -torch.logsumexp(torch.cat([alpha.gather(1, end), alpha.gather(1, end - 1)], 1), 1)

def collapse(path, blank=0):
    out, prev = [], None
    for s in path:
        if s != prev and s != blank: out.append(s)
        prev = s
    return out
#%% md
### Check 1: against brute force
For 6 frames and 3 symbols there are $3^6 = 729$ paths. Sum the probability of every path that collapses to the target and compare with the dynamic program.
#%%
import itertools
torch.manual_seed(0)
lp = torch.randn(6, 1, 3).log_softmax(-1)
for target in ([1, 2], [1, 1], [2, 1, 2]):
    brute = sum(math.exp(sum(lp[t, 0, s].item() for t, s in enumerate(path)))
                for path in itertools.product(range(3), repeat=6) if collapse(path) == target)
    n_paths = sum(collapse(path) == target for path in itertools.product(range(3), repeat=6))
    dp = math.exp(-ctc_nll(lp, torch.tensor([target]), torch.tensor([6]), torch.tensor([len(target)])).item())
    print(f"target {str(target):10s} {n_paths:3d} valid paths   brute force p = {brute:.6f}   forward algorithm p = {dp:.6f}")
#%% md
### Check 2: against PyTorch's `F.ctc_loss`, value and gradient
#%%
xb, yb, lens, ylens, _, _ = batch(8, np.random.default_rng(2))
logits = torch.randn(xb.shape[1], 8, P + 1, requires_grad=True)
mine = ctc_nll(logits.log_softmax(-1), yb, lens, ylens)
ref = F.ctc_loss(logits.log_softmax(-1), yb, lens, ylens, blank=0, reduction="none")
g_mine, = torch.autograd.grad(mine.sum(), logits); g_ref, = torch.autograd.grad(ref.sum(), logits)
print(f"max |loss difference| {(mine - ref).abs().max():.2e}   max |gradient difference| {(g_mine - g_ref).abs().max():.2e}")
#%% md
## Three ways to train the same network
The same 2-layer bidirectional GRU (64 units per direction) reads the spectrogram and outputs 9 scores per frame (blank or silence, and 8 phonemes):
1. **CTC**, given only the label sequence.
2. **Framewise cross-entropy with the true alignment**: an oracle segmentation, the best case for the hybrid approach. Silence frames are labelled 0. To read out labels, merge runs and drop 0.
3. **Framewise cross-entropy with a uniform segmentation**: what you can do with no aligner. Split the utterance into $L$ equal parts.

All are trained for the same number of steps on fresh utterances and evaluated by **label error rate** (LER): edit distance between output and truth, divided by the length of the truth.
#%%
class Recogniser(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.rnn = nn.GRU(NF, h, num_layers=2, bidirectional=True, batch_first=True)
        self.out = nn.Linear(2 * h, P + 1)
    def forward(self, x): return self.out(self.rnn(x)[0])                     # (B, T, P + 1)

def uniform_alignment(lens, ylens, labels, T):
    A = torch.zeros(len(lens), T, dtype=torch.long)
    for i, (n, L, y) in enumerate(zip(lens.tolist(), ylens.tolist(), labels)):
        A[i, :n] = torch.tensor(y)[(torch.arange(n) * L // n)]
    return A

def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]

def train(mode, steps=1500, seed=0):
    seed_everything(seed); rng = np.random.default_rng(seed)
    m = Recogniser().to(device); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1); t0 = time.time()
    for s in range(steps):
        xb, yb, lens, ylens, ab, labels = batch(64, rng)
        out = m(xb.to(device))
        if mode == "ctc":
            loss = (ctc_nll(out.log_softmax(-1).transpose(0, 1), yb.to(device), lens, ylens) / ylens.to(device)).mean()
        else:
            tgt = ab if mode == "oracle" else uniform_alignment(lens, ylens, labels, xb.shape[1])
            mask = (torch.arange(xb.shape[1])[None] < lens[:, None]).to(device)
            loss = F.cross_entropy(out[mask], tgt.to(device)[mask])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
    print(f"{mode:8s} trained in {time.time() - t0:.0f}s")
    return m

def evaluate(m, n=1000):
    xb, yb, lens, ylens, ab, labels = batch(n, np.random.default_rng(123))
    with torch.no_grad(): pred = m(xb.to(device)).argmax(-1).cpu()
    hyps = [collapse(pred[i, :lens[i]].tolist()) for i in range(n)]
    ler = sum(edit_distance(h, r) for h, r in zip(hyps, labels)) / sum(map(len, labels))
    exact = np.mean([h == r for h, r in zip(hyps, labels)])
    has_rep = [any(r[k] == r[k + 1] for k in range(len(r) - 1)) for r in labels]
    ler_rep = sum(edit_distance(h, r) for h, r, f in zip(hyps, labels, has_rep) if f) / sum(len(r) for r, f in zip(labels, has_rep) if f)
    extra = np.mean([len(h) - len(r) for h, r in zip(hyps, labels)])
    return ler, exact, ler_rep, extra

models = {mode: train(mode) for mode in ["ctc", "oracle", "uniform"]}
names = {"ctc": "CTC, labels only", "oracle": "framewise, true alignment", "uniform": "framewise, uniform alignment"}
results = {}
for mode, m in models.items():
    results[mode] = evaluate(m)
    ler, exact, ler_rep, extra = results[mode]
    print(f"{names[mode]:30s} LER {ler:6.1%}   exactly right {exact:6.1%}   LER with a repeated phoneme {ler_rep:6.1%}   output length − true length {extra:+.2f}")
#%% md
## What a CTC network outputs
The output distribution is **spiky**: blank almost everywhere, and each phoneme as a narrow peak of a frame or two, usually somewhere inside the true segment. CTC learns *that* each label occurs and in which order, not where segments begin and end. Two identical phonemes in a row need a blank between their peaks.
#%%
xb, yb, lens, ylens, ab, labels = batch(1, np.random.default_rng(7))
while not any(labels[0][k] == labels[0][k + 1] for k in range(len(labels[0]) - 1)):
    xb, yb, lens, ylens, ab, labels = batch(1, np.random.default_rng(int(time.time() * 1e6) % 2**31))
with torch.no_grad(): probs = models["ctc"](xb.to(device)).softmax(-1)[0].cpu()
fig, (a0, a1) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
a0.imshow(xb[0].T, aspect="auto", origin="lower", cmap="magma"); a0.set_ylabel("frequency bin")
a0.set_title(f"labels {labels[0]}; CTC output {collapse(probs.argmax(-1).tolist())}")
for t in range(1, lens[0]):
    if ab[0, t] != ab[0, t - 1]: a0.axvline(t - 0.5, color="w", lw=0.6)
a1.plot(probs[:, 0], color="lightgray", lw=2, label="blank")
for p in sorted(set(labels[0])): a1.plot(probs[:, p], lw=1.5, label=f"phoneme {p}")
for t in range(1, lens[0]):
    if ab[0, t] != ab[0, t - 1]: a1.axvline(t - 0.5, color="k", lw=0.4, ls=":")
a1.set(xlabel="frame", ylabel="p(symbol)"); a1.legend(ncol=6, fontsize=8, loc="center right"); plt.tight_layout(); plt.show()
#%%
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar([names[k] for k in results], [results[k][0] for k in results], color=["C0", "C2", "C3"])
ax.set_ylabel("label error rate (1,000 test utterances)"); ax.set_title("Same network, three training targets")
for i, k in enumerate(results): ax.text(i, results[k][0], f"{results[k][0]:.1%}", ha="center", va="bottom")
plt.xticks(fontsize=8); plt.tight_layout(); plt.show()
#%% md
## Takeaways
- **No segmentation needed.** Given only the label sequence, CTC trains the network to recognise unsegmented input. A naive uniform segmentation, the obvious alternative when no aligner is available, gives much worse framewise targets.
- **The blank does two jobs.** It absorbs the frames between label peaks, and it separates repeated labels. A framewise network trained on the true alignment cannot express "the same phoneme twice" unless a pause happens to separate the two, so it is weakest exactly on repeated phonemes, and its outputs are too short on average: neighbouring segments get merged.
- **Conditional independence.** CTC assumes the outputs at different frames are independent given the input, so on its own it is a weak language model. Practical systems add beam search with an external language model, or use attention-based encoder–decoders and RNN-Transducers (Graves, 2012) that condition on previous outputs.
- **Where it went:** CTC powered Google's and Baidu's recognisers in 2015–2016 and is still a standard loss for speech (wav2vec 2.0, 2020, is fine-tuned with CTC), handwriting and OCR. Whisper (2022) uses a Transformer encoder–decoder instead, trained on 680,000 hours of weakly labelled audio.
