#%% md
# 2019 — MuZero: Planning with a Learned Model

**Paper:** Julian Schrittwieser, Ioannis Antonoglou, Thomas Hubert, Karen Simonyan, Laurent Sifre, Simon Schmitt, Arthur Guez, Edward Lockhart, Demis Hassabis, Thore Graepel, Timothy Lillicrap & David Silver, *"Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model"* (arXiv 2019; Nature, 2020).

**The problem.** AlphaZero (notebook 43) searches with a perfect simulator: the rules of the game give the next position after every move, say which moves are legal, and say when the game is won. Most environments (Atari, robotics, the real world) come without such rules. Earlier model-based RL learned to predict the next *observation* (pixels), which is hard and mostly wasted effort: few pixels matter for the decision.

**MuZero learns only what planning needs.** Three functions, trained jointly:
- **representation** $s^0 = h_\theta(o_t)$: observation → hidden state,
- **dynamics** $(r^{k+1}, s^{k+1}) = g_\theta(s^k, a^{k+1})$: hidden state and action → predicted reward and next hidden state,
- **prediction** $(\mathbf p^k, v^k) = f_\theta(s^k)$: hidden state → policy prior and value.

The hidden state is not trained to reconstruct the board, or to mean anything at all. It is trained only so that, unrolled $K$ steps along the moves really played, the predicted rewards, values and policies match what happened:
$$\mathcal L = \sum_{k=0}^{K} \Big( \ell^r(u_{t+k}, r^k) + (z_{t+k} - v^k)^2 - \boldsymbol\pi_{t+k}^\top \log \mathbf p^k \Big)$$
with $u$ the observed rewards, $z$ the game outcome and $\boldsymbol\pi$ the visit distribution of the search that chose the move, as in AlphaZero. MCTS then plans entirely inside the learned model. As in the paper's board games, MuZero is told which moves are legal **at the root** of the search (the real position); inside the tree it gets nothing: no legal moves, no win check, no end of the game.

**Here:** tic-tac-toe, as in notebook 43, so that the learned policy can be checked against perfect play, and MuZero compared with AlphaZero, which has the rules.
#%% md
![Diagram: MuZero (Schrittwieser et al., 2019)](https://raw.githubusercontent.com/babushkai/neuralnetwork/main/assets/diagrams/48_2019_muzero.png)
#%%
{{SETUP}}
device = torch.device("cpu")          # one tiny network call per search step: the CPU is faster than a GPU here
torch.set_num_threads(1)
from functools import lru_cache
#%% md
## The game, perfect play, and what MuZero is allowed to see
The real environment (used only to play the actual moves and score games) and an exact minimax solver, as in notebook 43. The board is always seen from the side of the player to move (+1 = own stones). The reward of a move is +1 for the player who made it if it wins, else 0.
#%%
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
def winner(b):
    for i, j, k in LINES:
        if b[i] != 0 and b[i] == b[j] == b[k]: return b[i]
    return 0
def legal(b): return [i for i in range(9) if b[i] == 0]
def play(b, a): b = list(b); b[a] = 1; return tuple(-x for x in b)      # flip so the player to move is +1
def terminal_value(b):
    w = winner(b)
    if w != 0: return float(w)
    return 0.0 if not legal(b) else None
def env_step(b, a):
    """Real environment: next position, reward for the mover, game over?"""
    nb = play(b, a); tv = terminal_value(nb)
    return nb, (1.0 if tv == -1 else 0.0), tv is not None

@lru_cache(None)
def minimax(b):
    v = terminal_value(b)
    if v is not None: return v
    return max(-minimax(play(b, a)) for a in legal(b))
def optimal_moves(b):
    best = minimax(b); return {a for a in legal(b) if -minimax(play(b, a)) == best}
positions, stack, seen = [], [tuple([0] * 9)], set()
while stack:
    b = stack.pop()
    if b in seen or terminal_value(b) is not None: continue
    seen.add(b); positions.append(b); stack += [play(b, a) for a in legal(b)]
print(f"{len(positions)} reachable positions")
#%% md
## The three networks
Small MLPs (128 units). As in the paper, the hidden state is min–max normalised to $[0, 1]$ after every representation and dynamics step, which keeps it on one scale however far the model is unrolled. The reward head is a single logit (a reward is 0 or 1, so binary cross-entropy is a 2-bin version of the paper's categorical reward); the value is $\tanh$ of a scalar, from the point of view of the player to move.
#%%
LATENT, A = 64, 9
def mlp(i, o, h=128): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
def scale(s):
    lo, hi = s.min(-1, keepdim=True).values, s.max(-1, keepdim=True).values
    return (s - lo) / (hi - lo + 1e-5)
def encode(b): b = torch.tensor(b, dtype=torch.float32); return torch.cat([(b == 1).float(), (b == -1).float()])

class MuZeroNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.h, self.g, self.f = mlp(18, LATENT), mlp(LATENT + A, LATENT + 1), mlp(LATENT, A + 1)
    def represent(self, o): return scale(self.h(o))
    def dynamics(self, s, a):
        """Next hidden state and the reward logit (its sigmoid: probability that this move wins)."""
        out = self.g(torch.cat([s, F.one_hot(a, A).float()], -1)); return scale(out[..., :LATENT]), out[..., LATENT]
    def predict(self, s):
        out = self.f(s); return out[..., :A], torch.tanh(out[..., A])
#%% md
## MCTS inside the learned model
PUCT as in AlphaZero, with the changes MuZero needs: every edge carries a predicted reward, and a node's value is backed up as $r - v_{child}$ (the reward goes to the player who moved; the child's value belongs to the opponent). New nodes are created by the dynamics function, never by the rules. The same code can also expand nodes with the **real** game (exact next position, reward and end of game; the network still supplies priors and leaf values), which tells us how much the learned model costs.

One detail matters more than it looks: when several moves have the same score (early in training, when all values are about 0), ties must be broken at random. Python's `max` picks the first, so the search would always prefer move 0, the policy would learn that bias from the visit counts, and the next search would follow it. Without random tie-breaking, the policy can collapse onto move 0 and never recover.
#%%
class Node:
    __slots__ = ("prior", "state", "reward", "children", "N", "W", "terminal")
    def __init__(self, prior): self.prior, self.state, self.reward, self.children, self.N, self.W, self.terminal = prior, None, 0.0, {}, 0, 0.0, False
    def value(self): return self.W / self.N if self.N else 0.0

def expand(node, state, reward, logits, moves=range(A)):
    node.state, node.reward = state, reward
    p = torch.softmax(logits[list(moves)], -1).tolist()
    node.children = {a: Node(pa) for a, pa in zip(moves, p)}

@torch.inference_mode()
def mcts(net, board, sims, noise=False, true_model=False, c=1.5):
    root = Node(1.0); s = net.represent(encode(board)); logits, _ = net.predict(s)
    expand(root, board if true_model else s, 0.0, logits, legal(board))        # legal moves: known at the root only
    if noise:
        d = np.random.dirichlet([1.0] * len(root.children))
        for (a, ch), da in zip(root.children.items(), d): ch.prior = 0.75 * ch.prior + 0.25 * da
    for _ in range(sims):
        node, path = root, [root]
        while node.children and not node.terminal:                           # select
            sq = math.sqrt(node.N + 1)
            a, node = max(node.children.items(), key=lambda kv: (kv[1].reward - kv[1].value() if kv[1].N else 0.0)
                          + c * kv[1].prior * sq / (1 + kv[1].N) + 1e-6 * random.random())    # random tie-breaking
            path.append(node)
        parent = path[-2]
        if node.terminal: value = 0.0
        elif true_model:
            nb, r, done = env_step(parent.state, a)
            if done: node.state, node.reward, node.terminal, value = nb, r, True, 0.0
            else:
                logits, v = net.predict(net.represent(encode(nb))); expand(node, nb, r, logits, legal(nb)); value = v.item()
        else:
            s, r = net.dynamics(parent.state, torch.tensor(a))
            logits, v = net.predict(s); expand(node, s, torch.sigmoid(r).item(), logits); value = v.item()
        for nd in reversed(path):                                             # value is from the view of the player to move at nd
            nd.W += value; nd.N += 1; value = nd.reward - value
    pi = np.zeros(A, np.float32)
    for a, ch in root.children.items(): pi[a] = ch.N
    return pi / pi.sum()
#%% md
## Self-play and training
Each iteration plays 40 games against itself, every move chosen by a 30-simulation search in the learned model (Dirichlet noise at the root, moves sampled in proportion to the visit counts), stores them, and takes 500 gradient steps. Sampling every move, not only the first 3 as in notebook 43, keeps the games varied; with less exploration, learning here stalled, because the model first has to discover from outcomes alone what winning looks like. A training example is a position $t$ and the next $K = 5$ real moves; targets are the real rewards, the game outcome from the mover's side, and the search's visit distribution. Past the end of a game the targets are zero reward and zero value, so the model also learns that the game has ended. As in the paper, the gradient through each dynamics step is halved, and each unrolled step's loss is divided by $K$.
#%%
K, B = 5, 128

def self_play(net, sims=30, noise=True, explore=9):
    b, hist, done = tuple([0] * 9), [], False
    while not done:
        pi = mcts(net, b, sims, noise=noise)
        a = int(np.random.choice(A, p=pi)) if len(hist) < explore else int(np.argmax(pi))
        hist.append((b, a, pi)); b, r, done = env_step(b, a)
    T = len(hist); rew = np.zeros(T, np.float32); rew[-1] = r                 # only the last move can win
    z = np.array([(r if (T - 1 - t) % 2 == 0 else -r) for t in range(T)], np.float32)   # outcome for the player to move at t
    return {"obs": torch.stack([encode(h[0]) for h in hist]), "act": np.array([h[1] for h in hist]), "rew": rew, "z": z,
            "pi": np.array([h[2] for h in hist]), "T": T}

def sample_batch(buffer, rng):
    obs, acts, rews, vals, pis, mask = [], [], [], [], [], []
    for _ in range(B):
        g = buffer[rng.integers(len(buffer))]; t = int(rng.integers(g["T"]))
        idx = np.arange(t, t + K + 1); inside = idx < g["T"]; cl = np.minimum(idx, g["T"] - 1)
        obs.append(g["obs"][t]); acts.append(np.where(inside[:K], g["act"][cl[:K]], rng.integers(A, size=K)))
        rews.append(np.where(inside[:K], g["rew"][cl[:K]], 0.0)); vals.append(np.where(inside, g["z"][cl], 0.0))
        pis.append(g["pi"][cl]); mask.append(inside)
    f = lambda x, dt=torch.float32: torch.tensor(np.array(x), dtype=dt)
    return torch.stack(obs), f(acts, torch.long), f(rews), f(vals), f(pis), f(mask)

def loss_fn(net, batch):
    obs, acts, rews, vals, pis, mask = batch
    s = net.represent(obs); total = 0.0
    for k in range(K + 1):
        logits, v = net.predict(s)
        lk = (v - vals[:, k]) ** 2 - mask[:, k] * (pis[:, k] * F.log_softmax(logits, -1)).sum(-1)
        if k > 0: lk = lk + F.binary_cross_entropy_with_logits(r, rews[:, k - 1], reduction="none")
        total = total + (lk.mean() if k == 0 else lk.mean() / K)
        if k < K:
            s, r = net.dynamics(s, acts[:, k]); s = 0.5 * s + 0.5 * s.detach()   # scale the gradient by 1/2
    return total

@torch.inference_mode()
def policy_quality(net):
    """Fraction of reachable positions where the raw policy's top legal move (no search) is optimal."""
    ok = 0
    for b in positions:
        logits, _ = net.predict(net.represent(encode(b))); lg = legal(b)
        ok += lg[int(torch.argmax(logits[lg]))] in optimal_moves(b)
    return ok / len(positions)

seed_everything(0); rng = np.random.default_rng(0)
net = MuZeroNet(); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
buffer, quality, t0 = [], [policy_quality(net)], time.time()
for it in range(1, 51):
    for _ in range(40): buffer.append(self_play(net))
    buffer = buffer[-1000:]
    for _ in range(500):
        loss = loss_fn(net, sample_batch(buffer, rng)); opt.zero_grad(); loss.backward(); opt.step()
    quality.append(policy_quality(net))
    if it % 10 == 0: print(f"iteration {it:2d}: raw policy plays the optimal move in {quality[-1]:.1%} of positions | loss {loss.item():.3f} | {time.time() - t0:.0f}s")
plt.plot(np.arange(len(quality)) * 40, quality, marker="o"); plt.ylim(0, 1)
plt.xlabel("self-play games"); plt.ylabel("optimal-move rate, policy alone"); plt.title("MuZero on tic-tac-toe, never told the rules inside its search"); plt.show()
#%% md
## Against a perfect opponent
100 games against the minimax player (random among optimal moves), alternating who starts, as in notebook 43. Against perfect play the best result is a draw, so we count **losses**. The searches use the trained network with the learned model, or with the real game.
#%%
def match(choose, games=100, seed=0):
    rng_m = np.random.default_rng(seed); losses = draws = 0
    for g in range(games):
        b, me = tuple([0] * 9), g % 2 == 0
        while terminal_value(b) is None:
            a = choose(b) if me else rng_m.choice(sorted(optimal_moves(b)))
            b = play(b, a); me = not me
        if terminal_value(b) == 0: draws += 1
        elif me: losses += 1                                                  # the side to move has lost
    return losses, draws

def raw_policy(b):
    with torch.inference_mode(): logits, _ = net.predict(net.represent(encode(b)))
    lg = legal(b); return lg[int(torch.argmax(logits[lg]))]
agents = {
    "random moves": lambda b: random.choice(legal(b)),
    "policy network alone (no search)": raw_policy,
    "MCTS 30 sims, learned model, untrained net": lambda b, n0=MuZeroNet(): int(np.argmax(mcts(n0, b, 30))),
    "MCTS 30 sims, learned model": lambda b: int(np.argmax(mcts(net, b, 30))),
    "MCTS 30 sims, real game rules": lambda b: int(np.argmax(mcts(net, b, 30, true_model=True))),
}
random.seed(0)
for name, f in agents.items():
    l, d = match(f); print(f"{name:44s} lost {l:3d} / 100 against perfect play, drew {d}")
#%% md
## What the learned model knows about the rules
The dynamics function was never told how to win. Over every reachable position and every legal move, unrolled **one step from the real position**, does its predicted reward pick out exactly the moves that complete a line? And a longer check: unroll the model along the moves of real games from the empty board only, and see whether the win is still predicted at the right move.
#%%
pred, true = [], []
with torch.inference_mode():
    for b in positions:
        s = net.represent(encode(b))
        for a in legal(b):
            _, r = net.dynamics(s, torch.tensor(a)); pred.append(torch.sigmoid(r).item()); true.append(env_step(b, a)[1])
pred, true = np.array(pred), np.array(true)
print(f"{len(pred)} (position, move) pairs, {int(true.sum())} of them winning moves")
print(f"winning moves:     mean predicted reward {pred[true == 1].mean():.3f}, {np.mean(pred[true == 1] > 0.5):.1%} above 0.5")
print(f"non-winning moves: mean predicted reward {pred[true == 0].mean():.3f}, {np.mean(pred[true == 0] > 0.5):.1%} above 0.5")
np.random.seed(1); games = [self_play(net, noise=True, explore=9) for _ in range(300)]
hits, depth = [], []
with torch.inference_mode():
    for g in games:
        if g["rew"][-1] != 1: continue
        s = net.represent(g["obs"][0]); rs = []
        for a in g["act"]: s, r = net.dynamics(s, torch.tensor(int(a))); rs.append(torch.sigmoid(r).item())
        hits.append(int(np.argmax(rs)) == len(rs) - 1); depth.append(len(rs))
print(f"{len(hits)} decisive games (moves sampled from the search), unrolled from the empty board only: the largest predicted reward "
      f"falls on the real winning move in {np.mean(hits):.0%} (games of {min(depth)}–{max(depth)} moves; training unrolls K = {K})")
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist([pred[true == 0], pred[true == 1]], bins=40, label=["move does not win", "move wins"], log=True)
ax.set(xlabel="reward predicted by the dynamics function", ylabel="(position, move) pairs"); ax.legend(); plt.show()
#%% md
## Takeaways
- **Planning in a model that was never told the rules works.** Search inside the learned model loses far fewer games against perfect play than the policy network alone, so the learned dynamics, rewards and values are good enough to look ahead with, although the search never saw the rules, the win condition or the end of the game.
- **The model learns the rules it needs.** From the real position, its reward predictions pick out most winning moves, with some false alarms; unrolled from the empty board along real games, the largest predicted reward usually falls on the actual winning move, even in games longer than the $K = 5$ steps it was trained to unroll.
- **Learning the model costs data at this scale.** After 2,000 self-play games MuZero is still clearly weaker than AlphaZero after 1,000 (notebook 43), and the same trained network plays much better when it searches with the real rules instead of its own model. AlphaZero's search finds wins and blocks exactly from the first game; MuZero first has to learn from outcomes alone what a win looks like. The paper matched AlphaZero in Go, chess and shogi with far more compute (800 simulations per move, millions of games), and its main result was Atari, where no simulator was available to any agent.
- **Search improves the policy, and the improved policy is the target,** exactly as in AlphaZero. That loop is fragile: with too little exploration, or with search ties always broken toward the same move, the policy imitates its own bias and stops improving.
- **Where it went:** MuZero Reanalyse and EfficientZero (2021) made it sample-efficient by re-running the search on old data with the newest network; Sampled MuZero handles continuous actions; a MuZero agent optimised video compression on YouTube (2022). World-model agents in the same spirit (Dreamer, 2020–2023) learn from imagined rollouts instead of searching.
