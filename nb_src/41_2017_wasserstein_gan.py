#%% md
# 2017 — Wasserstein GAN

**Papers:** Martin Arjovsky & Léon Bottou, *"Towards Principled Methods for Training Generative Adversarial Networks"*, ICLR (2017); Martin Arjovsky, Soumith Chintala & Léon Bottou, *"Wasserstein GAN"*, ICML (2017); Ishaan Gulrajani, Faruk Ahmed, Martin Arjovsky, Vincent Dumoulin & Aaron Courville, *"Improved Training of Wasserstein GANs"*, NeurIPS (2017) (WGAN-GP).

**The problem.** A GAN's discriminator, trained to optimality, makes the generator minimise the Jensen–Shannon divergence between $p_{data}$ and $p_G$ (notebook 23). Real data lies on a thin, low-dimensional set; so does the output of a generator early in training. When the two sets do not overlap, JS is the constant $\log 2$ whatever their distance, a perfect discriminator exists, and its gradient carries no information about *which way* to move. In practice this showed up as instability, mode collapse, and a loss curve that says nothing about sample quality.

**The fix.** Measure the distance by the **Earth-Mover (Wasserstein-1) distance**: the least total "mass × distance" needed to move one distribution onto the other. It shrinks smoothly as the distributions approach, even with disjoint supports. By Kantorovich–Rubinstein duality,
$$W(p_{data}, p_G) = \sup_{\lVert f\rVert_L \le 1}\ \mathbb E_{x\sim p_{data}}[f(x)] - \mathbb E_{x\sim p_G}[f(x)],$$
a maximum over 1-Lipschitz functions $f$. A network, the **critic**, plays $f$: it outputs an unbounded score, not a probability. The generator minimises $-\mathbb E[f(G(z))]$. Two ways to keep $f$ Lipschitz:
- **weight clipping** (WGAN): clamp every critic weight to $[-c, c]$ after each step; simple, but it biases the critic toward overly simple functions.
- **gradient penalty** (WGAN-GP): add $\lambda\,\mathbb E_{\hat x}[(\lVert\nabla_{\hat x} f(\hat x)\rVert - 1)^2]$ on random points $\hat x$ between real and generated samples.

**This notebook:** (1) the paper's example of two distributions with disjoint support, where the GAN signal saturates and the Wasserstein signal does not; (2) GAN, WGAN and WGAN-GP on the ring of 8 Gaussians from notebook 23, over three seeds; (3) whether each loss tracks sample quality.
#%% md
![Diagram: Wasserstein GAN with gradient penalty (Arjovsky et al., 2017; Gulrajani et al., 2017)](https://raw.githubusercontent.com/babushkai/neuralnetwork/main/assets/diagrams/41_2017_wasserstein_gan.png)
#%%
{{SETUP}}
device = torch.device("cpu")          # tiny 2-D MLPs: the CPU is faster than a GPU here
torch.set_num_threads(4)
from scipy.optimize import linear_sum_assignment
#%% md
## 1. Disjoint supports: JS is flat, Wasserstein is not
The paper's example: $P_0$ is uniform on the segment $\{0\}\times[0,1]$ and $P_\theta$ on $\{\theta\}\times[0,1]$. Then $JS(P_0, P_\theta) = \log 2$ for every $\theta \ne 0$, $KL = \infty$, but $W(P_0, P_\theta) = |\theta|$. Only the Wasserstein distance tells a generator at $\theta = 1$ that $\theta = 0.5$ is better.

Empirically: put real data at $x \sim \mathcal N(-2, 0.1^2)$ and generated data at $\mathcal N(\theta, 0.1^2)$, train a discriminator and a critic to (near) optimality for each $\theta$, and measure the gradient each gives the generator with respect to $\theta$.
#%%
def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

def optimal_signal(theta, kind, steps=600, n=512):
    seed_everything(0); net = mlp(1, 1, 64); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    real = lambda: -2 + 0.1 * torch.randn(n, 1)
    for _ in range(steps):
        r, f = real(), theta + 0.1 * torch.randn(n, 1)
        if kind == "gan":
            loss = F.binary_cross_entropy_with_logits(net(r), torch.ones(n, 1)) + F.binary_cross_entropy_with_logits(net(f), torch.zeros(n, 1))
        else:                                                                  # critic with gradient penalty
            e = torch.rand(n, 1); xh = (e * r + (1 - e) * f).requires_grad_(True)
            g, = torch.autograd.grad(net(xh).sum(), xh, create_graph=True)
            loss = net(f).mean() - net(r).mean() + 10 * ((g.norm(dim=1) - 1) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    th = torch.tensor(float(theta), requires_grad=True)
    fake = th + 0.1 * torch.randn(n, 1)
    if kind == "gan": g_loss = torch.log1p(-torch.sigmoid(net(fake))).mean()   # original minimax generator loss
    else: g_loss = -net(fake).mean()
    grad, = torch.autograd.grad(g_loss, th)
    return grad.abs().item(), net

thetas = [-1.5, -1, 0, 1, 2, 4]
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
gap = np.linspace(0, 6, 301); axes[0].plot(gap, gap, label="Wasserstein-1 = gap")
axes[0].plot(gap, np.where(gap > 0.6, np.log(2), np.nan), label="Jensen–Shannon ≈ log 2 once the supports separate")
axes[0].set(xlabel="distance between real and generated data", title="distance as a function of the gap"); axes[0].legend(fontsize=8)
rows = []
for t in thetas:
    g_gan, d = optimal_signal(t, "gan"); g_w, f = optimal_signal(t, "wgan"); rows.append((t, g_gan, g_w))
    print(f"generated data at θ = {t:+.1f} (gap {t + 2:.1f}):  |∂ loss/∂θ|  GAN (minimax) {g_gan:.2e}   WGAN-GP critic {g_w:.3f}")
xs = torch.linspace(-4, 5, 400)[:, None]
_, d = optimal_signal(2, "gan"); _, f = optimal_signal(2, "wgan")
with torch.no_grad():
    axes[1].plot(xs, torch.sigmoid(d(xs)), label="GAN discriminator D(x)"); axes[1].plot(xs, f(xs) / f(xs).abs().max(), label="WGAN critic f(x) (rescaled)")
axes[1].axvspan(-2.3, -1.7, color="C2", alpha=0.2, label="real"); axes[1].axvspan(1.7, 2.3, color="C3", alpha=0.2, label="generated")
axes[1].set(title="trained at a gap of 4", xlabel="x"); axes[1].legend(fontsize=8)
r = np.array(rows); axes[2].semilogy(r[:, 0] + 2, r[:, 1], "o-", label="GAN (minimax loss)"); axes[2].semilogy(r[:, 0] + 2, r[:, 2], "o-", label="WGAN-GP")
axes[2].set(xlabel="gap", ylabel="|gradient for the generator|", title="signal reaching the generator"); axes[2].legend(fontsize=8)
plt.tight_layout(); plt.show()
#%% md
The GAN discriminator is a step: 1 on the real data, 0 on the generated data, flat in between. The generator sits on the flat part and gets almost no gradient (the "non-saturating" loss of notebook 23 rescues the magnitude, but the direction still comes from a saturated function). The critic is close to a line of slope 1 between the two sets, so the generator always gets a unit-size push toward the data.

## 2. The ring of 8 Gaussians, three objectives, three seeds
Same data and same generator and critic MLPs for all three. Settings follow the papers:
- **GAN:** non-saturating loss, Adam (lr $2\cdot10^{-4}$, $\beta_1 = 0.5$), one discriminator step per generator step (as in notebook 23).
- **WGAN:** weight clipping at $c = 0.01$, RMSProp, 5 critic steps per generator step.
- **WGAN-GP:** $\lambda = 10$, Adam ($\beta = (0.5, 0.9)$), 5 critic steps per generator step.

Every run gets 4,000 generator steps. The WGAN papers trained their toy models for 100,000 steps at learning rates of $5\cdot10^{-5}$ (clipping) and $10^{-4}$ (gradient penalty); with 25× fewer steps we raise both 5×, to $2.5\cdot10^{-4}$ and $5\cdot10^{-4}$. At the original rates both WGANs are still far from converged after 4,000 steps. Quality is measured as in notebook 23 (modes with at least 1% of the samples within 0.3 of their centre; fraction of samples that close to some mode) and by an exact empirical Wasserstein-1 distance between 1,000 generated and 1,000 real points, solved as an assignment problem.
#%%
angles = torch.arange(8) * 2 * math.pi / 8
CENTERS = torch.stack([torch.cos(angles), torch.sin(angles)], 1) * 2
def real_batch(n): return CENTERS[torch.randint(0, 8, (n,))] + 0.05 * torch.randn(n, 2)

def quality(G, n=5000):
    with torch.no_grad(): s = G(torch.randn(n, 8))
    dist = torch.cdist(s, CENTERS); near = dist.min(1).values < 0.3
    counts = torch.bincount(dist.argmin(1)[near], minlength=8)
    return int((counts > 0.01 * n).sum()), near.float().mean().item()

def w1(G, n=1000):
    with torch.no_grad(): a, b = G(torch.randn(n, 8)), real_batch(n)
    C = torch.cdist(a, b).numpy(); i, j = linear_sum_assignment(C); return C[i, j].mean()

def run(kind, seed, gen_steps=4000, B=256, log_every=200):
    seed_everything(seed)
    G, D = mlp(8, 2), mlp(2, 1)
    if kind == "gan":
        oG, oD, n_critic = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999)), torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999)), 1
    elif kind == "wgan":
        oG, oD, n_critic = torch.optim.RMSprop(G.parameters(), 2.5e-4), torch.optim.RMSprop(D.parameters(), 2.5e-4), 5
    else:
        oG, oD, n_critic = torch.optim.Adam(G.parameters(), 5e-4, betas=(0.5, 0.9)), torch.optim.Adam(D.parameters(), 5e-4, betas=(0.5, 0.9)), 5
    log = []
    for step in range(1, gen_steps + 1):
        for _ in range(n_critic):
            r, f = real_batch(B), G(torch.randn(B, 8)).detach()
            if kind == "gan":
                lossD = F.binary_cross_entropy_with_logits(D(r), torch.ones(B, 1)) + F.binary_cross_entropy_with_logits(D(f), torch.zeros(B, 1))
                signal = -lossD.item()
            else:
                est = D(r).mean() - D(f).mean(); lossD = -est; signal = est.item()   # signal: the critic's estimate of W
                if kind == "wgangp":
                    e = torch.rand(B, 1); xh = (e * r + (1 - e) * f).requires_grad_(True)
                    g, = torch.autograd.grad(D(xh).sum(), xh, create_graph=True)
                    lossD = lossD + 10 * ((g.norm(dim=1) - 1) ** 2).mean()
            oD.zero_grad(); lossD.backward(); oD.step()
            if kind == "wgan":
                with torch.no_grad():
                    for p in D.parameters(): p.clamp_(-0.01, 0.01)
        fake = G(torch.randn(B, 8))
        lossG = F.binary_cross_entropy_with_logits(D(fake), torch.ones(B, 1)) if kind == "gan" else -D(fake).mean()
        oG.zero_grad(); lossG.backward(); oG.step()
        if step % log_every == 0: log.append((step, signal, w1(G)))
    return G, D, np.array(log)

names = {"gan": "GAN", "wgan": "WGAN (clipping)", "wgangp": "WGAN-GP"}
runs, t0 = {}, time.time()
for kind in names:
    for seed in range(3):
        runs[kind, seed] = run(kind, seed)
        modes, hq = quality(runs[kind, seed][0])
        print(f"{names[kind]:16s} seed {seed}: modes {modes}/8   samples near a mode {hq:6.1%}   W1 to data {runs[kind, seed][2][-1, 2]:.3f}   ({time.time() - t0:.0f}s)")
#%%
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
real = real_batch(1000)
for i, kind in enumerate(names):
    for seed in range(3):
        ax = axes[i, seed]
        with torch.no_grad(): s = runs[kind, seed][0](torch.randn(1000, 8))
        ax.scatter(real[:, 0], real[:, 1], s=2, c="lightgray"); ax.scatter(s[:, 0], s[:, 1], s=2, c="C3")
        ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[], yticks=[], title=f"{names[kind]}, seed {seed}"); ax.set_aspect("equal")
plt.suptitle("generator samples (red) after 4,000 generator steps"); plt.tight_layout(); plt.show()
#%% md
## 3. Does the loss say how good the samples are?
For each run, plot the training signal (GAN: minus the discriminator loss; WGAN: the critic's estimate $\mathbb E f(\text{real}) - \mathbb E f(\text{fake})$) against the true Wasserstein-1 distance to the data, logged every 200 generator steps. A useful loss should go down when the samples get better.
#%%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, kind in zip(axes, names):
    corr = []
    for seed in range(3):
        log = runs[kind, seed][2]
        ax.plot(log[:, 2], log[:, 1], "o-", ms=3, label=f"seed {seed}"); corr.append(np.corrcoef(log[:, 1], log[:, 2])[0, 1])
    ax.set(xlabel="true W1 distance of samples to data (lower is better)", ylabel="training signal", title=f"{names[kind]}: correlation {np.mean(corr):+.2f}")
    ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
#%%
xx, yy = torch.meshgrid(torch.linspace(-3, 3, 150), torch.linspace(-3, 3, 150), indexing="xy")
grid = torch.stack([xx, yy], -1).view(-1, 2)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, kind in zip(axes, ["wgan", "wgangp"]):
    with torch.no_grad(): v = runs[kind, 0][1](grid).view(150, 150)
    cs = ax.contourf(xx, yy, v, levels=20, cmap="RdBu_r"); plt.colorbar(cs, ax=ax)
    ax.scatter(CENTERS[:, 0], CENTERS[:, 1], c="k", s=10); ax.set_aspect("equal"); ax.set_title(f"{names[kind]} critic (seed 0)")
plt.tight_layout(); plt.show()
#%% md
## Takeaways
- **The distance matters when supports do not overlap.** The optimal GAN discriminator saturates, and the gradient it passes to the generator falls by orders of magnitude as the gap grows; the Wasserstein critic passes a gradient of about 1 however far apart the distributions are.
- **More reliable training.** With the same networks and number of generator steps, one of the three GAN runs collapsed onto a single mode; every WGAN and WGAN-GP run covered all 8 modes.
- **A loss that means something.** The WGAN critic's estimate falls as the true distance to the data falls, so it can be used to monitor training and compare runs. The GAN discriminator's loss does not track sample quality at all. With the gradient penalty the estimate is noisier early in training, while the critic is still far from optimal, but it becomes accurate as the samples approach the data.
- **The Lipschitz constraint is the hard part.** Weight clipping works here, but its critic is restricted to simple, smooth functions (see its surface), and its samples sit less tightly on the modes than WGAN-GP's. Later work used spectral normalisation (Miyato et al., 2018), and StyleGAN (2019) used the non-saturating loss with an R1 gradient penalty, a descendant of this idea.
- **Where it went:** GANs remained the leading image generators until diffusion models (notebook 56) took over around 2021. Optimal transport survives in flow matching (notebook 61), whose straight-line paths come from the same idea of moving mass the shortest way.
