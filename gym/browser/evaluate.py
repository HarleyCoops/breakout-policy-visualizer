import json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from browser_env import Env, safe_actions

KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")
STARTS = [(c, vc) for c in range(2, 7) for vc in (-1, 1)]  # all 10 browser starts


def load(path):
    w = json.load(open(path))
    return {k: np.asarray(w[k], dtype=np.float64) for k in KEYS}


def logits(w, x):
    h1 = np.tanh(x @ w["W1"] + w["b1"])
    h2 = np.tanh(h1 @ w["W2"] + w["b2"])
    return h2 @ w["W3"] + w["b3"]


def play(w, start, mode, rng, cap=1000):
    e = Env(ball_c=start[0], vc=start[1])
    bounces = 0
    while not e.over and e.step_n < cap:
        z = logits(w, e.obs())
        if mode == "greedy":
            a = int(z.argmax())
        else:
            p = np.exp(z - z.max()); p /= p.sum()
            a = int(rng.choice(5, p=p))
        if e.step(a) == "bounce":
            bounces += 1
    return e.step_n, e.result or "cap", bounces, e.score


def report(w, n_sampled=1000, seed=0, cap=1000):
    rng = np.random.default_rng(seed)
    g = [play(w, s, "greedy", rng, cap) for s in STARTS]
    s = [play(w, STARTS[i % 10], "sampled", rng, cap) for i in range(n_sampled)]
    def summ(rows):
        steps = np.array([r[0] for r in rows]); res = [r[1] for r in rows]
        lost_before_20 = sum(1 for r in rows if r[1] == "game-over" and r[0] < 20)
        return {"median_steps": float(np.median(steps)), "mean_steps": float(steps.mean()),
                "min_steps": int(steps.min()),
                "pct_reach_20_or_clear": 100.0 * (1 - lost_before_20 / len(rows)),
                "pct_cleared": 100.0 * res.count("cleared") / len(rows),
                "mean_bricks": float(np.mean([r[3] for r in rows]))}
    return {"greedy": summ(g), "sampled": summ(s), "greedy_detail": g}


def oracle_best():
    out = []
    for st in STARTS:
        e = Env(ball_c=st[0], vc=st[1])
        acts, m, T = safe_actions(e, 1000)
        out.append((st, m, T))
    return out


if __name__ == "__main__":
    print("ORACLE max survivable steps per start (T = steps until board clears or horizon):")
    for st, m, T in oracle_best():
        print(f"  start col {st[0]} dir {st[1]:+d}: best {m} / T {T}")
    root = __import__("os").environ.get("VIS_ROOT", __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..")) + "/"
    for f in ["weights.json", "weights_repaired.json", "weights_v3.json", "weights_v4.json", "weights_browser_v5.json"]:
        r = report(load(root + f))
        print(f, "\n  greedy ", r["greedy"], "\n  sampled", r["sampled"])
