"""Experiment A: the failure gym's closed-form W3 surgery, on browser physics.
MINE greedy + sampled rollouts for the first state whose chosen action loses survivable
horizon; SOLVE minimal-norm edit W3[:,wrong] -= c*h2, W3[:,save] += c*h2; GATE on held-out
sampled play; keep the edit only if reach-20 rate does not drop. Repeat."""
import json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from browser_env import Env, safe_actions
from evaluate import load, report, KEYS, STARTS

rng = np.random.default_rng(0)
W = load(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "weights.json"))


def fwd(W, x):
    h1 = np.tanh(x @ W["W1"] + W["b1"]); h2 = np.tanh(h1 @ W["W2"] + W["b2"])
    return h2, h2 @ W["W3"] + W["b3"]


def mine(W, n=60):
    fails = []
    for i in range(n):
        e = Env(ball_c=STARTS[i % 10][0], vc=STARTS[i % 10][1])
        while not e.over and e.step_n < 400:
            x = e.obs(); h2, z = fwd(W, x)
            if i < 10:
                a = int(z.argmax())
            else:
                p = np.exp(z - z.max()); p /= p.sum(); a = int(rng.choice(5, p=p))
            safe, best, _ = safe_actions(e, 400)
            if a not in safe:
                fails.append((x, h2, z, a, max(safe, key=lambda s: z[s])))
                break
            e.step(a)
    return fails


def score(W):
    r = report(W, n_sampled=400, seed=123)
    return r["sampled"]["pct_reach_20_or_clear"], r["greedy"]["pct_reach_20_or_clear"]


base = score(W)
print("start: sampled reach20 %.1f%%  greedy %.0f%%" % base, flush=True)
kept, tried = 0, 0
for rnd in range(40):
    fails = mine(W)
    if not fails:
        print("no failures left"); break
    x, h2, z, wrong, save = fails[int(rng.integers(len(fails)))]
    margin = 2.0  # push the save action well ahead so sampling also picks it
    gap = z[wrong] - z[save]
    c = (gap + margin) / (2 * h2 @ h2)
    cand = {k: v.copy() for k, v in W.items()}
    cand["W3"][:, wrong] -= c * h2; cand["W3"][:, save] += c * h2
    s = score(cand); tried += 1
    keep = s[0] >= base[0]
    if keep:
        W, base, kept = cand, s, kept + 1
    print(f"edit {rnd+1}: {len(fails)} failures mined, c={c:.3f} -> sampled {s[0]:.1f}% greedy {s[1]:.0f}% "
          f"{'KEPT' if keep else 'rejected'}", flush=True)
print(f"final: kept {kept}/{tried}; sampled reach20 {base[0]:.1f}%, greedy {base[1]:.0f}%")
json.dump({k: W[k].tolist() for k in KEYS}, open("runs_A_surgery.json", "w"))
