#%% md
# 2020 — NeRF: Neural Radiance Fields

**Paper:** Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi & Ren Ng, *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV (2020). Positional encoding analysed in Tancik et al., *"Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains"*, NeurIPS (2020).

**The problem.** Given photos of a scene from known camera positions, render it from a new viewpoint. Earlier learned methods stored the scene in voxel grids or multiplane images, which cost memory cubic in resolution.

**NeRF stores the whole scene in the weights of one MLP.** The network maps a 3-D point $\mathbf x$ and a viewing direction $\mathbf d$ to a density $\sigma$ and a colour $\mathbf c$:
$$F_\theta(\mathbf x, \mathbf d) = (\sigma, \mathbf c)$$
A pixel is rendered by shooting a ray $\mathbf r(t) = \mathbf o + t\mathbf d$ through it and **volume rendering** samples $t_1 < … < t_N$ along the ray:
$$\hat C(\mathbf r) = \sum_{i=1}^N T_i\,\big(1 - e^{-\sigma_i \delta_i}\big)\,\mathbf c_i, \qquad T_i = \exp\Big(-\sum_{j<i} \sigma_j \delta_j\Big)$$
where $\delta_i = t_{i+1} - t_i$ and $T_i$ is the fraction of light that reaches sample $i$ unblocked. Every step is differentiable, so the MLP is trained only from the photos, with the loss $\lVert \hat C(\mathbf r) - C(\mathbf r)\rVert^2$ over random rays. No 3-D supervision is used.

**One trick matters a lot:** an MLP fed raw coordinates learns only smooth functions (spectral bias). NeRF first maps each coordinate through a **positional encoding** $\gamma(p) = (\sin 2^0\pi p, \cos 2^0\pi p, …, \sin 2^{L-1}\pi p, \cos 2^{L-1}\pi p)$, with $L = 10$ for positions and $L = 4$ for directions.

**Data:** no photos are downloaded. We define a small analytic scene (a sphere with a fine checkerboard texture, a smaller red sphere, a blue box), render 50 training views and 8 held-out test views with the same volume renderer and many samples per ray, and train NeRF on the training views only.
#%% md
![Diagram: Neural radiance field (Mildenhall et al., 2020)](https://raw.githubusercontent.com/babushkai/neuralnetwork/main/assets/diagrams/54_2020_nerf.png)
#%%
{{SETUP}}
#%% md
## The scene and the cameras
#%%
def scene(x):
    """Ground-truth density (N,) and colour (N, 3) at points x (N, 3)."""
    def soft(sd): return torch.sigmoid(-sd / 0.015)                         # occupancy from a signed distance
    d1 = x.norm(dim=-1) - 0.6                                               # textured sphere at the origin
    d2 = (x - torch.tensor([0.55, 0.55, 0.35], device=x.device)).norm(dim=-1) - 0.25
    q = (x - torch.tensor([-0.55, 0.45, -0.45], device=x.device)).abs() - 0.22; d3 = q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)
    occ = torch.stack([soft(d1), soft(d2), soft(d3)], -1)
    checker = ((torch.floor(4 * x[:, 0]) + torch.floor(4 * x[:, 1]) + torch.floor(4 * x[:, 2])) % 2)[:, None]
    c1 = checker * torch.tensor([0.95, 0.85, 0.3], device=x.device) + (1 - checker) * torch.tensor([0.15, 0.35, 0.2], device=x.device)
    cols = torch.stack([c1, torch.tensor([0.9, 0.15, 0.1], device=x.device).expand_as(c1), torch.tensor([0.2, 0.3, 0.9], device=x.device).expand_as(c1)], 1)
    sigma = 60 * occ.sum(-1)
    color = (occ[..., None] * cols).sum(1) / occ.sum(-1, keepdim=True).clamp(min=1e-6)
    return sigma, color

H = W = 64; FOCAL = 0.5 * W / math.tan(math.radians(40) / 2); NEAR, FAR = 1.8, 4.6

def camera(azim, elev, radius=3.2):
    """Camera-to-world rotation (3, 3) and origin (3,) for a camera looking at the origin."""
    o = torch.tensor([math.cos(elev) * math.cos(azim), math.sin(elev), math.cos(elev) * math.sin(azim)]) * radius
    fwd = -o / o.norm(); right = torch.linalg.cross(fwd, torch.tensor([0.0, 1.0, 0.0])); right /= right.norm(); up = torch.linalg.cross(right, fwd)
    return torch.stack([right, up, -fwd], 1), o

def rays(R, o):
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    dirs = torch.stack([(i - W / 2 + 0.5) / FOCAL, -(j - H / 2 + 0.5) / FOCAL, -torch.ones_like(i)], -1)
    d = dirs @ R.T; d = d / d.norm(dim=-1, keepdim=True)
    return o.expand(H, W, 3).reshape(-1, 3), d.reshape(-1, 3)
#%% md
## Volume rendering
The same function renders the ground truth (from the analytic scene, 256 samples per ray) and the network's images (48 stratified samples per ray: one uniform random sample in each of 48 equal bins, so that training sees every depth, not a fixed grid). The background is white.
#%%
def render(field, o, d, n_samples=48, stratified=False, chunk=8192):
    out_rgb, out_depth = [], []
    for k in range(0, len(o), chunk):
        oc, dc = o[k:k + chunk].to(device), d[k:k + chunk].to(device)
        t = torch.linspace(NEAR, FAR, n_samples + 1, device=device)
        lo, hi = t[:-1].expand(len(oc), n_samples), t[1:].expand(len(oc), n_samples)
        t = lo + (hi - lo) * (torch.rand_like(lo) if stratified else 0.5)
        pts = oc[:, None] + t[..., None] * dc[:, None]
        sigma, rgb = field(pts.reshape(-1, 3), dc[:, None].expand_as(pts).reshape(-1, 3))
        sigma, rgb = sigma.view(len(oc), n_samples), rgb.view(len(oc), n_samples, 3)
        delta = torch.cat([t[:, 1:] - t[:, :-1], torch.full_like(t[:, :1], 1e10)], 1)
        alpha = 1 - torch.exp(-sigma * delta)
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-10], 1), 1)[:, :-1]
        w = alpha * trans                                                     # contribution of each sample
        out_rgb.append((w[..., None] * rgb).sum(1) + (1 - w.sum(1, keepdim=True)))   # composite on white
        out_depth.append((w * t).sum(1) + (1 - w.sum(1)) * FAR)
    return torch.cat(out_rgb), torch.cat(out_depth)

gt_field = lambda x, d: scene(x)
rng = np.random.default_rng(0)
train_cams = [camera(rng.uniform(0, 2 * math.pi), rng.uniform(math.radians(5), math.radians(60))) for _ in range(50)]
test_cams = [camera(2 * math.pi * (k + 0.5) / 8, math.radians(25 + 15 * (k % 2))) for k in range(8)]
def dataset(cams):
    O, D, C = [], [], []
    for R, o in cams:
        ro, rd = rays(R, o)
        with torch.no_grad(): c, _ = render(gt_field, ro, rd, n_samples=256)
        O.append(ro); D.append(rd); C.append(c.cpu())
    return torch.cat(O), torch.cat(D), torch.cat(C)
t0 = time.time(); O_tr, D_tr, C_tr = dataset(train_cams); O_te, D_te, C_te = dataset(test_cams)
print(f"{len(train_cams)} training views and {len(test_cams)} test views of {H}×{W} pixels ({len(O_tr):,} training rays), rendered in {time.time() - t0:.1f}s")
fig, axes = plt.subplots(1, 8, figsize=(16, 2.3))
for k, ax in enumerate(axes): ax.imshow(C_tr[k * H * W:(k + 1) * H * W].view(H, W, 3).clamp(0, 1)); ax.axis("off")
plt.suptitle("some training views"); plt.tight_layout(); plt.show()
#%% md
## The NeRF MLP
As in the paper, but narrower (128 instead of 256 units, 6 layers instead of 8): position goes through the MLP with a skip connection that re-injects $\gamma(\mathbf x)$ halfway; density is read out *before* the direction is added (so geometry cannot depend on the viewpoint); colour comes from a final layer that also sees $\gamma(\mathbf d)$.
#%%
def posenc(p, L):
    if L == 0: return p
    freqs = (2.0 ** torch.arange(L, device=p.device)) * math.pi
    ang = p[..., None] * freqs                                                # (N, 3, L)
    return torch.cat([p, torch.sin(ang).flatten(1), torch.cos(ang).flatten(1)], -1)

class NeRF(nn.Module):
    def __init__(self, L_x=10, L_d=4, w=128):
        super().__init__()
        self.L_x, self.L_d = L_x, L_d
        ix, id_ = 3 + 6 * L_x, 3 + 6 * L_d
        self.a = nn.Sequential(nn.Linear(ix, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU())
        self.b = nn.Sequential(nn.Linear(w + ix, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w))
        self.sigma = nn.Linear(w, 1)
        self.rgb = nn.Sequential(nn.Linear(w + id_, w // 2), nn.ReLU(), nn.Linear(w // 2, 3))
    def forward(self, x, d):
        ex = posenc(x, self.L_x)
        h = self.b(torch.cat([self.a(ex), ex], -1))
        sigma = F.softplus(self.sigma(F.relu(h))[:, 0] - 1)
        rgb = torch.sigmoid(self.rgb(torch.cat([h, posenc(d, self.L_d)], -1)))
        return sigma, rgb

def psnr(a, b): return -10 * torch.log10(F.mse_loss(a.clamp(0, 1), b)).item()

def train(L_x, L_d, steps=3000, B=1024, seed=0):
    seed_everything(seed); m = NeRF(L_x, L_d).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))   # exponential decay to lr/10, as in the paper
    t0, curve = time.time(), []
    for s in range(steps):
        idx = torch.randint(0, len(O_tr), (B,))
        pred, _ = render(m, O_tr[idx], D_tr[idx], stratified=True)
        loss = F.mse_loss(pred, C_tr[idx].to(device)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (s + 1) % 750 == 0:
            with torch.no_grad(): te, _ = render(m, O_te, D_te)
            curve.append((s + 1, psnr(te.cpu(), C_te)))
    print(f"L_x = {L_x:2d}, L_d = {L_d}: trained in {time.time() - t0:.0f}s | test PSNR by step: " + ", ".join(f"{s}: {p:.1f} dB" for s, p in curve))
    return m, curve

nerf, curve_pe = train(10, 4)
nerf_raw, curve_raw = train(0, 0)
#%% md
## Novel views
The 8 test cameras are at azimuths and elevations no training camera used. As a baseline that knows nothing about 3-D, we also show the **nearest training photo** (by camera position) for each test view.
#%%
def view(field, k, O, D, n=48):
    with torch.no_grad(): c, dep = render(field, O[k * H * W:(k + 1) * H * W], D[k * H * W:(k + 1) * H * W], n_samples=n)
    return c.cpu().view(H, W, 3).clamp(0, 1), dep.cpu().view(H, W)

def nearest_train(k):
    o = test_cams[k][1]; j = int(np.argmin([(o - c[1]).norm().item() for c in train_cams]))
    return C_tr[j * H * W:(j + 1) * H * W].view(H, W, 3)

rows = {"ground truth": [], "NeRF (positional encoding)": [], "NeRF without positional encoding": [], "nearest training photo": [], "NeRF depth": []}
scores = {k: [] for k in rows}
for k in range(len(test_cams)):
    gt = C_te[k * H * W:(k + 1) * H * W].view(H, W, 3)
    pe, dep = view(nerf, k, O_te, D_te); raw, _ = view(nerf_raw, k, O_te, D_te); nn_img = nearest_train(k)
    for name, img in [("ground truth", gt), ("NeRF (positional encoding)", pe), ("NeRF without positional encoding", raw), ("nearest training photo", nn_img)]:
        rows[name].append(img); scores[name].append(psnr(img, gt))
    rows["NeRF depth"].append(dep)
for name in ["NeRF (positional encoding)", "NeRF without positional encoding", "nearest training photo"]:
    print(f"{name:34s} mean PSNR on the 8 test views: {np.mean(scores[name]):5.1f} dB")
fig, axes = plt.subplots(5, 8, figsize=(16, 10.5))
for r, (name, imgs) in enumerate(rows.items()):
    for k, img in enumerate(imgs):
        ax = axes[r, k]; ax.imshow(img, cmap="viridis_r" if name == "NeRF depth" else None); ax.set_xticks([]); ax.set_yticks([])
        if k == 0: ax.set_ylabel(name.replace(" (", "\n(").replace(" without", "\nwithout").replace(" training", "\ntraining"), fontsize=9)
        if name not in ("ground truth", "NeRF depth"): ax.set_title(f"{scores[name][k]:.1f} dB", fontsize=8)
plt.suptitle("held-out viewpoints"); plt.tight_layout(); plt.show()
#%% md
## What the network learned is 3-D geometry
The depth row above was never supervised: it is the expected ray-termination distance $\sum_i w_i t_i$ under the learned density. A slice of the learned density through the scene, next to the true density, shows the objects' outlines. Inside an object the learned density is lower and uneven: once a ray is blocked at the surface nothing behind it reaches the camera, so the photos say nothing about the interior beyond "dense enough to be opaque".
#%%
g = torch.linspace(-1.1, 1.1, 200)
for name, z in [("z = 0 (through the textured sphere)", 0.0), ("z = 0.35 (through the red sphere)", 0.35)]:
    pts = torch.stack(torch.meshgrid(g, g, indexing="xy") + (torch.full((200, 200), z),), -1).view(-1, 3).to(device)
    with torch.no_grad(): s_true, _ = scene(pts); s_pred, _ = nerf(pts, torch.zeros_like(pts))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, s, title in zip(axes, [s_true, s_pred], ["true density", "learned density"]):
        im = ax.imshow(s.cpu().view(200, 200), origin="lower", extent=[-1.1, 1.1, -1.1, 1.1], cmap="magma", vmax=60); ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=axes); fig.suptitle(f"slice at {name}", fontsize=10); plt.show()
#%% md
## Takeaways
- **A scene is a function.** An MLP from (position, direction) to (density, colour), plus a differentiable volume renderer, is enough to learn geometry and appearance from posed images, with no 3-D labels. The learned depth and density are by-products of explaining the photos consistently.
- **Positional encoding is what makes detail possible.** Without it, the same network learns a blurry scene and the checkerboard disappears. With Fourier features, the network can represent the high frequencies that the photos contain.
- **What full NeRF adds:** hierarchical sampling (a coarse network decides where a fine network samples), 8 layers of 256 units, 192 samples per ray, and 100–300k steps of 4,096 rays (1–2 days on a GPU). We use a single network, 48 stratified samples per ray and 3,000 steps of 1,024 rays.
- **Where it went:** Instant-NGP (Müller et al., 2022) replaced most of the MLP with a multiresolution hash grid and trained in seconds. 3-D Gaussian Splatting (Kerbl et al., 2023) replaced the field with millions of explicit Gaussians rasterised in real time, keeping the same idea of fitting a differentiable renderer to photos.
