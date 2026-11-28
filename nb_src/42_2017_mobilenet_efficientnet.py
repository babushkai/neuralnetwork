#%% md
# 2017–2019 — MobileNet and EfficientNet: Efficient Convolutional Networks

**Papers:** Andrew G. Howard et al., *"MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications"* (2017); Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov & Liang-Chieh Chen, *"MobileNetV2: Inverted Residuals and Linear Bottlenecks"*, CVPR (2018); Mingxing Tan & Quoc V. Le, *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"*, ICML (2019). Depthwise separable convolutions: Sifre (2014), Chollet's Xception (2017).

**The problem.** VGG and ResNet (notebooks 27 and 30) spend billions of multiply–adds per image. Phones need networks 10–100× cheaper with little loss of accuracy.

**MobileNet's idea: factor the convolution.** A standard $k\times k$ convolution from $M$ to $N$ channels on an $H\times W$ map costs $k^2 M N H W$ multiply–adds: every output channel looks at every input channel at every offset. A **depthwise separable** convolution splits this into
1. a **depthwise** $k\times k$ convolution, one filter per input channel ($k^2 M H W$), which mixes space, and
2. a **pointwise** $1\times 1$ convolution ($M N H W$), which mixes channels.

The cost ratio is $\frac{1}{N} + \frac{1}{k^2}$, about 8–9× cheaper for $3\times3$ kernels.

**MobileNetV2** wraps this in an **inverted residual** block: expand the channels 6× with a $1\times1$ convolution, apply the depthwise $3\times3$ in the wide space, project back down with a **linear** $1\times1$ (no ReLU, which would destroy information in a narrow space), and add a residual connection between the narrow ends.

**EfficientNet** asked how to spend extra compute. A network can be made deeper, wider, or fed higher-resolution images. Tan & Le found that scaling all three together, by the **compound rule**
$$\text{depth} \times \alpha^\phi,\quad \text{width} \times \beta^\phi,\quad \text{resolution} \times \gamma^\phi,\qquad \alpha\beta^2\gamma^2 \approx 2,$$
(with $\alpha = 1.2,\ \beta = 1.1,\ \gamma = 1.15$, found by grid search) gives more accuracy per FLOP than scaling any one of them.

**Data:** "cluttered digits": an 8×8 scikit-learn digit, enlarged to 10–14 pixels, placed at a random position on a 32×32 canvas together with fragments of other digits and noise. At a resolution of 16×16 the digit is only 5–7 pixels high, so resolution matters.
#%% md
![Diagram: MobileNetV2 inverted residual block, and EfficientNet compound scaling](https://raw.githubusercontent.com/babushkai/neuralnetwork/main/assets/diagrams/42_2017_mobilenet_efficientnet.png)
#%%
{{SETUP}}
#%%
{{DIGITS}}
Xtr8, ytr, Xte8, yte = load_digits_tensors()

def cluttered(X8, y, n, seed, canvas=32):
    g = torch.Generator().manual_seed(seed); out = torch.zeros(n, 1, canvas, canvas); labels = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        for k in range(3):                                                      # two clutter fragments, then the digit
            j = torch.randint(len(X8), (1,), generator=g).item()
            s = int(torch.randint(10, 15, (1,), generator=g))
            img = F.interpolate(X8[j:j + 1], size=(s, s), mode="bilinear", align_corners=False)[0, 0]
            if k < 2:                                                           # a random 6×6 piece of another digit
                a, b = torch.randint(0, s - 6, (2,), generator=g).tolist(); img = img[a:a + 6, b:b + 6]
            h, w = img.shape; r, c = torch.randint(0, canvas - h + 1, (1,), generator=g).item(), torch.randint(0, canvas - w + 1, (1,), generator=g).item()
            out[i, 0, r:r + h, c:c + w] = torch.maximum(out[i, 0, r:r + h, c:c + w], img)
            if k == 2: labels[i] = y[j]
    return (out + 0.15 * torch.randn(out.shape, generator=g)).clamp(0, 1), labels

t0 = time.time()
Xtr, Ytr = cluttered(Xtr8, ytr, 12000, seed=0); Xte, Yte = cluttered(Xte8, yte, 3000, seed=1)
Xtr, Ytr, Xte, Yte = Xtr.to(device), Ytr.to(device), Xte.to(device), Yte.to(device)
print(f"{len(Xtr)} training and {len(Xte)} test images (test digits never appear in training), built in {time.time() - t0:.0f}s")
fig, axes = plt.subplots(1, 10, figsize=(15, 1.8))
for k, ax in enumerate(axes): ax.imshow(Xtr[k, 0].cpu(), cmap="gray"); ax.set_title(f"label {Ytr[k].item()}", fontsize=8); ax.axis("off")
plt.show()
#%% md
## 1. The cost of a convolution, counted
A forward hook on every convolution counts multiply–adds exactly: (output elements) × (input channels per group) × $k^2$. We compare one $3\times3$ layer with 64 input and 64 output channels on a 16×16 map, and also time a stack of 10 such layers on the CPU, because fewer FLOPs do not always mean proportionally less time.
#%%
def count_macs(model, res):
    macs = []
    def hook(m, i, o):
        if isinstance(m, nn.Conv2d): macs.append(o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1])
        elif isinstance(m, nn.Linear): macs.append(o.numel() * m.in_features)
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    was = model.training; model.eval()
    with torch.no_grad(): model(torch.zeros(1, 1, res, res, device=next(model.parameters()).device))
    model.train(was); [h.remove() for h in hs]
    return sum(macs)

M = N = 64; k = 3; HW = 16
standard = nn.Conv2d(M, N, k, padding=1, bias=False)
separable = nn.Sequential(nn.Conv2d(M, M, k, padding=1, groups=M, bias=False), nn.Conv2d(M, N, 1, bias=False))
def macs_of(layer):
    out = []; h = [m.register_forward_hook(lambda m, i, o: out.append(o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] ** 2)) for m in layer.modules() if isinstance(m, nn.Conv2d)]
    layer(torch.zeros(1, M, HW, HW)); [x.remove() for x in h]; return sum(out)
ms, md = macs_of(standard), macs_of(separable)
print(f"standard 3×3 conv:        {sum(p.numel() for p in standard.parameters()):6d} weights  {ms:10,d} multiply–adds   (formula k²MNHW = {k * k * M * N * HW * HW:,})")
print(f"depthwise + pointwise:    {sum(p.numel() for p in separable.parameters()):6d} weights  {md:10,d} multiply–adds   (formula k²MHW + MNHW = {k * k * M * HW * HW + M * N * HW * HW:,})")
print(f"ratio {md / ms:.3f}  (theory 1/N + 1/k² = {1 / N + 1 / k ** 2:.3f})")
x = torch.randn(32, M, HW, HW)
for name, layer in [("standard", standard), ("separable", separable)]:
    stack = nn.Sequential(*[layer] * 10).eval()
    with torch.no_grad():
        for _ in range(3): stack(x)
        t0 = time.perf_counter(); [stack(x) for _ in range(20)]; dt = (time.perf_counter() - t0) / 20
    print(f"10 {name:9s} layers, batch 32, CPU: {dt * 1e3:6.1f} ms per forward pass")
#%% md
## 2. Three networks with the same layout
All three have a stem, four stages at strides 1, 2, 2, 2 with 16, 24, 32 and 64 channels, a $1\times1$ head to 128 channels, global pooling and a linear classifier. They differ only in the block:
- **standard:** two $3\times3$ convolutions per block (VGG/ResNet style, with a residual connection when shapes match);
- **MobileNetV1:** depthwise $3\times3$ then pointwise $1\times1$;
- **MobileNetV2:** expand $1\times1$ (×6), depthwise $3\times3$, linear projection $1\times1$, residual connection.
#%%
def conv_bn(i, o, k=3, s=1, groups=1, act=True):
    layers = [nn.Conv2d(i, o, k, s, k // 2, groups=groups, bias=False), nn.BatchNorm2d(o)]
    return nn.Sequential(*layers, nn.ReLU6()) if act else nn.Sequential(*layers)

class Block(nn.Module):
    def __init__(self, kind, i, o, s, t=6):
        super().__init__()
        self.res = s == 1 and i == o
        if kind == "standard": self.f = nn.Sequential(conv_bn(i, o, 3, s), conv_bn(o, o, 3, act=False))
        elif kind == "v1": self.f = nn.Sequential(conv_bn(i, i, 3, s, groups=i), conv_bn(i, o, 1))
        else:
            h = i * t
            self.f = nn.Sequential(*([conv_bn(i, h, 1)] if t != 1 else []), conv_bn(h, h, 3, s, groups=h), conv_bn(h, o, 1, act=False))
        self.post = nn.ReLU6() if kind == "standard" else nn.Identity()
    def forward(self, x):
        y = self.f(x)
        return self.post(x + y if self.res else y)

STAGES = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 2, 2), (6, 64, 2, 2)]           # (expansion t, channels, blocks n, stride s), as in MobileNetV2

class Net(nn.Module):
    def __init__(self, kind="v2", width=1.0, depth=1.0):
        super().__init__()
        ch = lambda c: max(8, int(round(c * width / 4)) * 4)
        layers, c_in = [conv_bn(1, ch(16), 3)], ch(16)
        for t, c, n, s in STAGES:
            for b in range(math.ceil(n * depth)):
                layers.append(Block(kind, c_in, ch(c), s if b == 0 else 1, t)); c_in = ch(c)
        layers.append(conv_bn(c_in, ch(128), 1))
        self.features, self.head = nn.Sequential(*layers), nn.Linear(ch(128), 10)
    def forward(self, x): return self.head(self.features(x).mean((2, 3)))

def train(model, res, epochs=15, seed=0):
    seed_everything(seed); model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4); n_batches = math.ceil(len(Xtr) / 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * n_batches)
    rs = lambda x: x if res == 32 else F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr), device=device)
        for b in range(n_batches):
            idx = perm[b * 128:(b + 1) * 128]
            loss = F.cross_entropy(model(rs(Xtr[idx])), Ytr[idx]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad(): acc = torch.cat([model(rs(Xte[i:i + 500])).argmax(1) for i in range(0, len(Xte), 500)]).eq(Yte).float().mean().item()
    return acc

results = {}
for kind, name in [("standard", "standard convolutions"), ("v1", "MobileNetV1 (separable)"), ("v2", "MobileNetV2 (inverted residual)")]:
    m = Net(kind); t0 = time.time(); acc = train(m, 32)
    results[name] = (sum(p.numel() for p in m.parameters()), count_macs(m, 32), acc)
    print(f"{name:32s} {results[name][0]:8,d} parameters  {results[name][1] / 1e6:6.2f} M multiply–adds  test accuracy {acc:.3f}  ({time.time() - t0:.0f}s)")
#%% md
## 3. Compound scaling
Start from MobileNetV2 at resolution 16 (the "B0" of this notebook) and give it about 3.7× the compute in four ways: only deeper, only wider, only higher resolution, or all three by the compound rule with $\phi = 2$ (depth × 1.44, width × 1.21, resolution × 1.32). Each is trained with two seeds.
#%%
a, b, g, phi = 1.2, 1.1, 1.15, 2
configs = {"B0 (base)": (1.0, 1.0, 16), "deeper only": (3.7, 1.0, 16), "wider only": (1.0, 1.92, 16),
           "higher resolution only": (1.0, 1.0, 30), "compound (φ = 2)": (a ** phi, b ** phi, round(16 * g ** phi))}
scaling = {}
for name, (d, w, r) in configs.items():
    m = Net("v2", width=w, depth=d); macs = count_macs(m, r)
    accs = [train(Net("v2", width=w, depth=d), r, seed=s) for s in range(2)]
    scaling[name] = (macs, np.mean(accs), np.std(accs))
    print(f"{name:24s} depth ×{d:4.2f}  width ×{w:4.2f}  resolution {r:2d}  {macs / 1e6:5.2f} M multiply–adds  ({macs / count_macs(Net('v2'), 16):.1f}× B0)  accuracy {np.mean(accs):.3f} ± {np.std(accs):.3f}")
#%%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for name, (p, macs, acc) in results.items():
    axes[0].scatter(macs / 1e6, acc, s=60); axes[0].annotate(f"{name}\n{p / 1e3:.0f}k params", (macs / 1e6, acc), fontsize=8, xytext=(5, -10), textcoords="offset points")
axes[0].set(xscale="log", xlabel="multiply–adds per image (millions, log scale)", ylabel="test accuracy", title="same layout, different blocks (resolution 32)")
for name, (macs, acc, sd) in scaling.items():
    axes[1].errorbar(macs / 1e6, acc, yerr=sd, fmt="o", capsize=3); axes[1].annotate(name, (macs / 1e6, acc), fontsize=8, xytext=(5, 3), textcoords="offset points")
axes[1].set(xlabel="multiply–adds per image (millions)", ylabel="test accuracy (mean of 2 seeds)", title="spending ~3.7× the compute of B0")
plt.tight_layout(); plt.show()
#%% md
## Takeaways
- **Factoring the convolution** cuts multiply–adds and weights by exactly the predicted $1/N + 1/k^2$ (about 8× here). Wall-clock savings are smaller than the FLOP savings: depthwise convolutions do little arithmetic per byte of memory they read, so they run far below the hardware's peak.
- **The trade-off is real at small scale.** MobileNetV1 needs about 11× fewer multiply–adds and 9× fewer weights than the standard network, and gives up several points of accuracy on this task. MobileNetV2's inverted residuals, which filter in a wide space and keep the residual stream narrow and linear, win most of that accuracy back while still using fewer weights and multiply–adds than standard convolutions.
- **Which dimension to scale depends on the task.** Here the digits are only 5–7 pixels high at resolution 16, so input resolution is the bottleneck: resolution alone gives the most accuracy for the extra compute, width helps less, and depth alone helps not at all. The compound rule, whose coefficients EfficientNet found by grid search on ImageNet, lands between them. Tan & Le's claim is that on natural images, where depth, width and resolution all limit accuracy, balancing them beats any single one; the general lesson that survives here is to spend compute where the bottleneck is, rather than only on depth. (Two seeds on a small dataset: read small differences as indicative only.)
- **Where it went:** MobileNetV3 (2019) and EfficientNet were found partly by neural architecture search; EfficientNetV2 (2021) and ConvNeXt (2022) revisited the design for faster training. Depthwise convolutions are now inside many hybrid models, including the short causal convolutions in Mamba and Gated DeltaNet (notebooks 65 and 76).
