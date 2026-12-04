"""Weight-editing experiments for GridPolicyMLP on the exact browser physics.

Label for every visited state = the set of actions that keep the maximal survivable
horizon (exact DP over the deterministic ball path). Loss = -log P(safe set), which is
exactly what matters for the browser's default *sampled* mode.

modes:
  readout  edit only W3, b3 (165 numbers); hidden features frozen
  full     edit all 17,253 numbers, with an L2 anchor pulling toward the original weights
DAgger: states come from rollouts of the *current* edited policy (sampled + some random
actions), so the edits are scored on the states the policy actually reaches.
"""
import json, sys, time, argparse
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from browser_env import Env, safe_actions
from evaluate import load, report, KEYS, STARTS

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="full")
ap.add_argument("--anchor", type=float, default=1e-4)
ap.add_argument("--iters", type=int, default=12)
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--eps", type=float, default=0.15)       # random-action rate in exploration rollouts
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", default=__import__("os").environ.get("VIS_ROOT", __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..")) + "/weights.json")
ap.add_argument("--out", required=True)
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
W0 = load(args.init)
W = {k: v.copy() for k, v in W0.items()}
trainable = ["W3", "b3"] if args.mode == "readout" else list(KEYS)


def forward(W, X):
    a1 = X @ W["W1"] + W["b1"]; h1 = np.tanh(a1)
    a2 = h1 @ W["W2"] + W["b2"]; h2 = np.tanh(a2)
    z = h2 @ W["W3"] + W["b3"]
    return h1, h2, z


def loss_grad(W, X, M):
    """M: (n,5) 0/1 mask of safe actions. Returns loss, grads."""
    h1, h2, z = forward(W, X)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    ps = (p * M).sum(1)
    loss = -np.log(ps + 1e-12).mean()
    q = p * M / (ps[:, None] + 1e-12)
    dz = (p - q) / len(X)
    g = {"W3": h2.T @ dz, "b3": dz.sum(0)}
    if args.mode != "readout":
        dh2 = dz @ W["W3"].T * (1 - h2 ** 2)
        g["W2"] = h1.T @ dh2; g["b2"] = dh2.sum(0)
        dh1 = dh2 @ W["W2"].T * (1 - h1 ** 2)
        g["W1"] = X.T @ dh1; g["b1"] = dh1.sum(0)
    for k in g:
        loss += 0.5 * args.anchor * ((W[k] - W0[k]) ** 2).sum()
        g[k] = g[k] + args.anchor * (W[k] - W0[k])
    return loss, g


def act(W, x, mode):
    _, _, z = forward(W, x[None])
    z = z[0]
    if mode == "greedy":
        return int(z.argmax())
    p = np.exp(z - z.max()); p /= p.sum()
    return int(rng.choice(5, p=p))


def collect(W, n_eps, eps, cap=400):
    X, M = [], []
    for i in range(n_eps):
        e = Env(ball_c=STARTS[i % 10][0], vc=STARTS[i % 10][1])
        # a few random warm-up moves so the paddle is not always at col 4
        mode = "greedy" if i % 4 == 0 else "sampled"
        while not e.over and e.step_n < cap:
            x = e.obs()
            safe, best, T = safe_actions(e, 400)
            m = np.zeros(5); m[safe] = 1
            X.append(x); M.append(m)
            a = int(rng.integers(5)) if rng.random() < eps else act(W, x, mode)
            e.step(a)
            # once the game is unwinnable (best < remaining), stop wasting labels on it
            if best <= 1:
                break
    return np.array(X), np.array(M)


adam = {k: (np.zeros_like(W[k]), np.zeros_like(W[k])) for k in trainable}
t_adam = 0
DX, DM = [], []
log = []
best_score = None
t0 = time.time()
for it in range(args.iters):
    X, M = collect(W, args.episodes, args.eps)
    DX.append(X); DM.append(M)
    AX, AM = np.concatenate(DX), np.concatenate(DM)
    for ep in range(args.epochs):
        idx = rng.permutation(len(AX))
        for s in range(0, len(AX), 512):
            b = idx[s:s + 512]
            L, g = loss_grad(W, AX[b], AM[b])
            t_adam += 1
            for k in trainable:
                m, v = adam[k]
                m[:] = 0.9 * m + 0.1 * g[k]; v[:] = 0.999 * v + 0.001 * g[k] ** 2
                W[k] -= args.lr * (m / (1 - 0.9 ** t_adam)) / (np.sqrt(v / (1 - 0.999 ** t_adam)) + 1e-8)
    L, _ = loss_grad(W, AX, AM)
    r = report(W, n_sampled=500, seed=it)
    dist = float(np.sqrt(sum(((W[k] - W0[k]) ** 2).sum() for k in KEYS)))
    row = {"iter": it + 1, "states": len(AX), "loss": float(L), "edit_l2": dist,
           "greedy": r["greedy"], "sampled": r["sampled"], "elapsed_s": round(time.time() - t0)}
    log.append(row)
    print(json.dumps({k: row[k] for k in ("iter", "states", "loss", "edit_l2", "elapsed_s")}),
          "| greedy reach20 %.0f%% clear %.0f%% | sampled reach20 %.1f%% clear %.1f%% median %d" % (
              r["greedy"]["pct_reach_20_or_clear"], r["greedy"]["pct_cleared"],
              r["sampled"]["pct_reach_20_or_clear"], r["sampled"]["pct_cleared"], r["sampled"]["median_steps"]),
          flush=True)
    json.dump({k: W[k].tolist() for k in KEYS}, open(args.out + ".last.json", "w"))
    score = (r["sampled"]["pct_reach_20_or_clear"], r["greedy"]["pct_cleared"], r["sampled"]["pct_cleared"])
    if it == 0 or score > best_score:
        best_score, row["best"] = score, True
        json.dump({k: W[k].tolist() for k in KEYS}, open(args.out + ".json", "w"))
    json.dump({"args": vars(args), "log": log}, open(args.out + ".log.json", "w"))
