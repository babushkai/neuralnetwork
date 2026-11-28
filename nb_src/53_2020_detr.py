#%% md
# 2020 — DETR: Detection as Set Prediction with Transformers

**Paper:** Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov & Sergey Zagoruyko, *"End-to-End Object Detection with Transformers"*, ECCV (2020). Generalised IoU: Rezatofighi et al., CVPR (2019). Hungarian algorithm: Kuhn (1955).

**The problem.** YOLO and Faster R-CNN (notebook 37) predict many overlapping candidate boxes from anchors or grid cells and rely on hand-designed steps: assigning ground truth to anchors by IoU thresholds, and **non-maximum suppression (NMS)** to delete duplicates afterwards. Those heuristics are tuned per dataset and are not learned.

**DETR predicts a set, directly.** A CNN extracts a feature map; a Transformer encoder lets every location attend to every other; a Transformer decoder takes $N$ learned **object queries** (here $N = 8$) and outputs $N$ (class, box) pairs in parallel, where the class may be "no object" (∅). Training compares the predicted set with the ground-truth set, padded with ∅ to size $N$:
1. **Bipartite matching.** Find the one-to-one assignment $\hat\sigma$ of predictions to targets with the lowest total cost, with the Hungarian algorithm:
$$\hat\sigma = \arg\min_{\sigma} \sum_i \Big[-\hat p_{\sigma(i)}(c_i) + \lambda_{L1}\lVert b_i - \hat b_{\sigma(i)}\rVert_1 + \lambda_{iou}\,\big(1 - \mathrm{GIoU}(b_i, \hat b_{\sigma(i)})\big)\Big]$$
2. **Set loss.** Cross-entropy on the classes of all $N$ predictions (matched ones toward their target, unmatched ones toward ∅), and box losses (L1 and GIoU) on the matched ones.

Because each object is matched to exactly one prediction, the loss itself punishes duplicates: a second box on the same object is pushed to ∅. Self-attention between the queries lets them coordinate who predicts what. No anchors, no NMS.

**Data:** the synthetic 64×64 scenes of notebook 37 (1–4 squares, discs and triangles), so the two detectors can be compared directly.
#%% md
![Diagram: DETR (Carion et al., 2020)](https://raw.githubusercontent.com/babushkai/neuralnetwork/main/assets/diagrams/53_2020_detr.png)
#%%
{{SETUP}}
from scipy.optimize import linear_sum_assignment
#%% md
## The scenes (as in notebook 37), IoU and GIoU
Boxes are stored as (centre x, centre y, width, height), normalised to $[0, 1]$.
#%%
IMG, CLASSES, NQ = 64, ["square", "disc", "triangle"], 8
C = len(CLASSES)                                                             # class index C means "no object"
yy, xx = torch.meshgrid(torch.arange(IMG), torch.arange(IMG), indexing="ij")

def scene(rng):
    img = torch.rand(IMG, IMG) * 0.25
    boxes = []
    for _ in range(rng.integers(1, 5)):
        c = int(rng.integers(3)); w = int(rng.integers(10, 26)); h = w if c != 2 else int(rng.integers(10, 26))
        x0, y0 = int(rng.integers(0, IMG - w)), int(rng.integers(0, IMG - h))
        if c == 0: m = (xx >= x0) & (xx < x0 + w) & (yy >= y0) & (yy < y0 + h)
        elif c == 1: m = ((xx - x0 - w / 2) ** 2 + (yy - y0 - h / 2) ** 2) <= (w / 2) ** 2
        else: m = (yy >= y0) & (yy < y0 + h) & ((xx - x0 - w / 2).abs() <= (yy - y0 + 1) * w / (2 * h))
        img[m] = 0.5 + 0.5 * float(rng.random())
        boxes.append((c, (x0 + w / 2) / IMG, (y0 + h / 2) / IMG, w / IMG, h / IMG))
    return img, boxes

def batch(n, rng):
    imgs, targets = [], []
    for _ in range(n):
        img, b = scene(rng); imgs.append(img)
        t = torch.tensor(b, dtype=torch.float32).view(-1, 5); targets.append({"labels": t[:, 0].long(), "boxes": t[:, 1:]})
    return torch.stack(imgs)[:, None], targets

def xyxy(b): return torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)

def iou_giou(a, b):
    """Pairwise IoU and generalised IoU between (N, 4) and (M, 4) boxes in xyxy format."""
    lt, rb = torch.max(a[:, None, :2], b[None, :, :2]), torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    union = area(a)[:, None] + area(b)[None] - inter; iou = inter / union
    hull = (torch.max(a[:, None, 2:], b[None, :, 2:]) - torch.min(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    return iou, iou - (hull - union) / hull                                  # GIoU < 0 when boxes are apart: a gradient even without overlap
#%% md
## The model
- **Backbone:** the CNN trunk of notebook 37's TinyYOLO, 64×64 → an 8×8 map of 128 features.
- **Encoder:** 2 Transformer layers over the 64 locations, with learned row and column position embeddings.
- **Decoder:** 3 layers. The $N = 8$ queries are learned embeddings; each layer self-attends among the queries and cross-attends to the encoded image. (A simplification: DETR starts from zero and adds the query embeddings at every layer; here they are the initial decoder input.)
- **Heads:** a linear layer for $C + 1$ class scores and a 3-layer MLP for the box, applied after **every** decoder layer, since DETR's auxiliary losses on intermediate layers help it train.
#%%
class DETR(nn.Module):
    def __init__(self, d=128, heads=4, enc=2, dec=3):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1)]
        self.backbone = nn.Sequential(*c(1, 32), nn.MaxPool2d(2), *c(32, 64), nn.MaxPool2d(2), *c(64, 128), nn.MaxPool2d(2), *c(128, d))
        self.row, self.col = nn.Parameter(torch.randn(8, d // 2) * 0.1), nn.Parameter(torch.randn(8, d // 2) * 0.1)
        layer = lambda cls: cls(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.ModuleList([layer(nn.TransformerEncoderLayer) for _ in range(enc)])
        self.decoder = nn.ModuleList([layer(nn.TransformerDecoderLayer) for _ in range(dec)])
        self.queries = nn.Parameter(torch.randn(NQ, d) * 0.1)
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, C + 1)
        self.box = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))
    def forward(self, x):
        f = self.backbone(x).flatten(2).transpose(1, 2)                      # (B, 64, d)
        pos = torch.cat([self.row[:, None].expand(8, 8, -1), self.col[None].expand(8, 8, -1)], -1).view(64, -1)
        m = f + pos
        for l in self.encoder: m = l(m)
        q, outs = self.queries.expand(len(x), -1, -1), []
        for l in self.decoder:
            q = l(q, m); h = self.norm(q)
            outs.append((self.cls(h), torch.sigmoid(self.box(h))))
        return outs                                                           # one (logits, boxes) per decoder layer
#%% md
## Hungarian matching and the set loss
`scipy.optimize.linear_sum_assignment` solves the assignment problem exactly. Weights as in the paper: $\lambda_{L1} = 5$, $\lambda_{iou} = 2$, and the ∅ class weighted 0.1 in the cross-entropy because most queries are empty.

To test whether the matching matters, the same model is also trained with two **fixed assignments**, which skip the search for the best permutation:
- **annotation order:** the $k$-th object in the label list goes to query $k$. The list order is arbitrary (here, the order the generator drew the shapes), as it is in real datasets.
- **left to right:** objects sorted by the $x$ coordinate of their centre, a canonical order that a network can learn to follow.
#%%
W_L1, W_IOU = 5.0, 2.0
CLASS_W = torch.ones(C + 1); CLASS_W[C] = 0.1

def hungarian(logits, boxes, targets, assign="hungarian"):
    """(query indices, target indices) for each image. Costs for the whole batch are computed at once, then split per image."""
    sizes = [len(t["labels"]) for t in targets]
    if assign == "annotation": return [(torch.arange(n), torch.arange(n)) for n in sizes]
    if assign == "left_to_right": return [(torch.arange(n), t["boxes"][:, 0].argsort()) for n, t in zip(sizes, targets)]
    labels, tb = torch.cat([t["labels"] for t in targets]).to(device), torch.cat([t["boxes"] for t in targets]).to(device)
    with torch.no_grad():
        p, b = logits.flatten(0, 1).softmax(-1), boxes.flatten(0, 1)
        cost = -p[:, labels] + W_L1 * torch.cdist(b, tb, p=1) - W_IOU * iou_giou(xyxy(b), xyxy(tb))[1]
        cost = cost.view(len(targets), NQ, -1).cpu()
    out = []
    for i, c in enumerate(cost.split(sizes, -1)):
        qi, ti = linear_sum_assignment(c[i].numpy()); out.append((torch.as_tensor(qi), torch.as_tensor(ti)))
    return out

def set_loss(outs, targets, assign="hungarian"):
    n_obj, total = max(sum(len(t["labels"]) for t in targets), 1), 0.0
    for logits, boxes in outs:                                                # auxiliary loss after every decoder layer
        idx = hungarian(logits, boxes, targets, assign)
        bi = torch.cat([torch.full_like(q, i) for i, (q, _) in enumerate(idx)]).to(device); qi = torch.cat([q for q, _ in idx]).to(device)
        tl = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, idx)]).to(device)
        tb = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, idx)]).to(device)
        cls_t = torch.full(logits.shape[:2], C, dtype=torch.long, device=device); cls_t[bi, qi] = tl
        pb = boxes[bi, qi]
        l1 = (pb - tb).abs().sum(); giou = (1 - torch.diag(iou_giou(xyxy(pb), xyxy(tb))[1])).sum()
        total = total + F.cross_entropy(logits.flatten(0, 1), cls_t.flatten(), weight=CLASS_W.to(device)) + (W_L1 * l1 + W_IOU * giou) / n_obj
    return total / len(outs)

def train(assign="hungarian", steps=4000, seed=0):
    seed_everything(seed); rng = np.random.default_rng(seed)
    model = DETR().to(device); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05); t0, losses = time.time(), []
    for s in range(steps):
        x, t = batch(64, rng)
        loss = set_loss(model(x.to(device)), t, assign)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.1); opt.step(); sched.step(); losses.append(loss.item())
    print(f"{assign}: {steps} steps in {time.time() - t0:.0f}s, final loss {np.mean(losses[-100:]):.3f}")
    return model, losses

detr, _ = train("hungarian")
detr_annot, _ = train("annotation")
detr_ltr, _ = train("left_to_right")
#%% md
## Evaluation: mAP, with and without NMS
Each query gives one detection: its most likely real class, with that class's probability as the score. We compute VOC-style AP@0.5 exactly as in notebook 37, once on the raw set of predictions and once after the same greedy NMS that YOLO needed, and count **duplicates**: pairs of same-class detections with score above 0.3 and IoU above 0.5.
#%%
def detections(model, x, layer=-1):
    with torch.no_grad(): logits, boxes = model(x.to(device))[layer]
    p = logits.softmax(-1)[..., :C].cpu(); score, cls = p.max(-1); bx = xyxy(boxes.cpu()) * IMG
    return [[(int(cls[i, q]), score[i, q].item(), bx[i, q]) for q in range(NQ)] for i in range(len(x))]

def nms(dets, thr=0.5):
    out = []
    for c in range(C):
        ds = sorted([d for d in dets if d[0] == c], key=lambda d: -d[1])
        while ds:
            best = ds.pop(0); out.append(best)
            ds = [d for d in ds if iou_giou(best[2][None], d[2][None])[0].item() <= thr]
    return out

def average_precision(dets, gts, c, thr=0.5):
    records, n_gt = [], 0
    for d, g in zip(dets, gts):
        gb = xyxy(g["boxes"][g["labels"] == c]) * IMG; n_gt += len(gb); used = torch.zeros(len(gb), dtype=torch.bool)
        for k, s_, b in sorted([x for x in d if x[0] == c], key=lambda x: -x[1]):
            ok = False
            if len(gb):
                ious = iou_giou(b[None], gb)[0][0]; ious[used] = 0; j = ious.argmax()
                if ious[j] >= thr: used[j] = True; ok = True
            records.append((s_, ok))
    records.sort(key=lambda r: -r[0]); tp = np.cumsum([r[1] for r in records]); fp = np.cumsum([not r[1] for r in records])
    rec, prec = tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1)
    return sum(max(prec[rec >= r], default=0) for r in np.linspace(0, 1, 11)) / 11

def duplicates(dets, conf=0.3):
    n = 0
    for d in dets:
        d = [x for x in d if x[1] > conf]
        n += sum(1 for i in range(len(d)) for j in range(i + 1, len(d)) if d[i][0] == d[j][0] and iou_giou(d[i][2][None], d[j][2][None])[0].item() > 0.5)
    return n / len(dets)

x_test, gts = batch(500, np.random.default_rng(999))
for name, m in [("Hungarian matching", detr), ("fixed: annotation order", detr_annot), ("fixed: left to right", detr_ltr)]:
    m.eval(); dets = detections(m, x_test)
    raw = np.mean([average_precision(dets, gts, c) for c in range(C)]); with_nms = np.mean([average_precision([nms(d) for d in dets], gts, c) for c in range(C)])
    confident = np.mean([sum(s > 0.3 for _, s, _ in d) for d in dets])
    print(f"{name:24s} mAP@0.5 without NMS {raw:.3f}   with NMS {with_nms:.3f}   duplicates per image {duplicates(dets):.3f}   "
          f"confident boxes per image {confident:.2f} (true objects {np.mean([len(g['labels']) for g in gts]):.2f})")
#%% md
### Duplicates, layer by layer
The decoder's self-attention lets the queries see each other's guesses and drop a box that another query already covers. The DETR paper measured this by applying the prediction heads after each decoder layer: NMS helps the first layer a lot and the last layer hardly at all. Same measurement here, for the Hungarian model.
#%%
for layer in range(len(detr.decoder)):
    dets = detections(detr, x_test, layer)
    raw = np.mean([average_precision(dets, gts, c) for c in range(C)]); with_nms = np.mean([average_precision([nms(d) for d in dets], gts, c) for c in range(C)])
    print(f"after decoder layer {layer + 1}: mAP@0.5 without NMS {raw:.3f}, with NMS {with_nms:.3f} (NMS adds {with_nms - raw:+.3f})   duplicates per image {duplicates(dets):.2f}")
#%%
fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))
dets = detections(detr, x_test[:10])
for a, img, d in zip(axes.flat, x_test[:10], dets):
    a.imshow(img[0], cmap="gray", vmin=0, vmax=1)
    for k, s_, b in d:
        if s_ < 0.3: continue
        a.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color=f"C{k + 1}", lw=2))
        a.text(b[0], b[1] - 1, f"{CLASSES[k]} {s_:.2f}", color=f"C{k + 1}", fontsize=7)
    a.set_xticks([]); a.set_yticks([])
plt.suptitle("DETR on unseen scenes: every query's prediction with score > 0.3, no NMS"); plt.tight_layout(); plt.show()
#%% md
## What each query learned
The paper's Figure 7: plot the centres of the boxes each query predicts over many test images. Without being told to, the queries divide the work, each specialising in a region of the image (and some in large or small objects).
#%%
with torch.no_grad(): logits, boxes = detr(x_test.to(device))[-1]
keep = (logits.softmax(-1)[..., C] < 0.5).cpu(); boxes = boxes.cpu()
fig, axes = plt.subplots(1, NQ, figsize=(18, 2.6))
for q, ax in enumerate(axes):
    b = boxes[keep[:, q], q]
    ax.scatter(b[:, 0], b[:, 1], s=4, c=b[:, 2] * b[:, 3], cmap="viridis", vmin=0, vmax=0.12)
    ax.set(xlim=(0, 1), ylim=(1, 0), xticks=[], yticks=[], title=f"query {q}: {keep[:, q].float().mean():.0%} used"); ax.set_aspect("equal")
plt.suptitle("predicted box centres per query on 500 test images (colour: box area)", y=1.04); plt.show()
#%% md
## Takeaways
- **Detection as set prediction.** With Hungarian matching and no NMS, DETR reaches the same mAP as YOLO with NMS on these scenes (notebook 37), and NMS adds almost nothing to it.
- **Duplicates are removed by the decoder, layer by layer.** After the first decoder layer, queries still often predict the same object and NMS helps; each further layer of query-to-query attention removes more duplicates, and NMS helps less, as in the paper's ablation. At this tiny training budget some duplicates remain, mostly with lower scores, which is why they barely affect the mAP.
- **The loss needs an assignment that does not depend on arbitrary choices.** Assigning objects to queries in annotation order makes training fail: the target for query $k$ is whichever object happened to be listed $k$-th, which the image cannot predict. A canonical order (left to right) works as well as Hungarian matching on these simple scenes. Matching needs no such rule, which matters when objects overlap, are hard to order, or number in the hundreds.
- **Learned specialisation.** Each query settles on a region of the image and a range of box sizes, which replaces the anchors and grid cells of earlier detectors.
- **Costs.** DETR converged slowly (500 epochs on COCO against Faster R-CNN's 36) and was weak on small objects. Deformable DETR (2021) attends to a few sampled points instead of the whole map; DINO-DETR (2022) and RT-DETR (2023) made the approach the state of the art in accuracy and in real-time detection. The same set-prediction loss is used for segmentation (Mask2Former, 2022) and in SAM's mask decoder (2023).
