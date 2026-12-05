# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.1,<3", "requests>=2.31", "huggingface_hub>=0.34"]
# ///
"""Bounded LLM repair loop for the TRAINED GridPolicyMLP on the browser Breakout physics.

One round:
  1. MINE   - play the incumbent policy, grade every visited state with an exact oracle,
              and list the states where the policy puts probability on a losing action.
  2. EDIT   - a hosted LLM (the editor) reads those failures through tools and proposes
              scalar weight edits. It never controls the paddle and never sees gate seeds.
  3. GATE   - the verifier applies the data-only patch and compares candidate and incumbent
              on fresh matched seeds. Only the verifier decides promotion.
  4. RECORD - every prompt, tool call, patch and verifier report is written to disk and
              published. A rejected patch is kept in the record and never replaces weights.
After the last round a separate audit, never shown to the editor, compares the selected
policy with the original trained weights.

The physics is an exact port of src/main.js in HarleyCoops/breakout-policy-visualizer.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

VERSION = "1.0.0"
KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"W1": (500, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 5), "b3": (5,)}
ACTIONS = ["no-op", "up", "down", "left", "right"]
PADDLE_ROW, PADDLE_W = 8, 2
BRICKS0 = frozenset(r * 10 + c for r in (1, 2, 3) for c in range(1, 9))
STARTS = [(c, vc) for c in range(2, 7) for vc in (-1, 1)]  # the 10 possible browser starts
WALL_IDX = sorted({(r * 10 + c) * 5 + 3 for i in range(10) for (r, c) in ((0, i), (9, i), (i, 0), (i, 9))})

# ---- frozen protocol constants (also written to plan.json before any editing) ----
STEP_CAP = 600            # the browser game has no step limit; a cleared board takes ~250-300 steps
MAX_EDITS = 64            # scalar assignments per patch
VALUE_LIMIT = 100.0
PRACTICE_GAMES = 128
PROMOTION_GAMES = 512
AUDIT_GAMES = 1024
MINE_GAMES = 120
PROBE_LIMIT = 3000
GAIN_THRESHOLD = 0.10
GATE_RULE = ("changed>0 and gain>0.10 and gain-2*paired_SE>0 (sampled play, matched seeds) "
             "and greedy_mean_bricks(candidate)>=greedy_mean_bricks(incumbent) on the 10 starts")


def mine_seeds(r):
    return range(20000 + 1000 * r, 20000 + 1000 * r + MINE_GAMES)


def practice_seeds(r):
    return range(40000 + PRACTICE_GAMES * r, 40000 + PRACTICE_GAMES * (r + 1))


def promotion_seeds(r):
    return range(60000 + PROMOTION_GAMES * r, 60000 + PROMOTION_GAMES * (r + 1))


AUDIT_SEEDS = range(90000, 90000 + AUDIT_GAMES)


# ============================== game (exact port of main.js) ==============================
class Env:
    __slots__ = ("paddle", "r", "c", "vr", "vc", "bricks", "prev", "over", "score", "step_n", "result")

    def __init__(self, ball_c=4, vc=1, paddle=4, r=6, vr=-1, bricks=BRICKS0):
        self.paddle, self.r, self.c, self.vr, self.vc = paddle, r, ball_c, vr, vc
        self.bricks = set(bricks)
        self.prev = []
        self.over, self.score, self.step_n, self.result = False, 0, 0, None

    def copy(self):
        e = Env.__new__(Env)
        e.paddle, e.r, e.c, e.vr, e.vc = self.paddle, self.r, self.c, self.vr, self.vc
        e.bricks, e.prev = set(self.bricks), list(self.prev)
        e.over, e.score, e.step_n, e.result = self.over, self.score, self.step_n, self.result
        return e

    def active(self):
        """Indices of the non-wall observation entries that are 1."""
        idx = [(PADDLE_ROW * 10 + self.paddle + k) * 5 for k in range(PADDLE_W)]
        idx.append((self.r * 10 + self.c) * 5 + 1)
        idx.extend(b * 5 + 2 for b in self.bricks)
        idx.extend((r * 10 + c) * 5 + 4 for (r, c) in self.prev)
        return idx

    def obs(self):
        x = np.zeros(500, dtype=np.float64)
        x[WALL_IDX] = 1
        x[self.active()] = 1
        return x

    def key(self):
        return (self.paddle, self.r, self.c, self.vr, self.vc, tuple(sorted(self.bricks)), tuple(self.prev))

    def step(self, a):
        assert not self.over
        self.prev = [(self.r, self.c)] + [(PADDLE_ROW, self.paddle + k) for k in range(PADDLE_W)]
        if a == 3:
            self.paddle = max(1, self.paddle - 1)
        if a == 4:
            self.paddle = min(9 - PADDLE_W, self.paddle + 1)
        r, c, vr, vc = self.r, self.c, self.vr, self.vc
        nr, nc = r + vr, c + vc
        ev = None
        if nc <= 0 or nc >= 9:
            vc = -vc
            nc = c + vc
        if nr <= 0:
            vr = -vr
            nr = r + vr
        if nr * 10 + nc in self.bricks:
            self.bricks.discard(nr * 10 + nc)
            self.score += 1
            vr = -vr
            nr = r + vr
            ev = "brick"
        if nr == PADDLE_ROW and self.paddle <= nc < self.paddle + PADDLE_W:
            vr = -abs(vr)
            nr = PADDLE_ROW - 1
            ev = ev or "bounce"
        if nr >= 9:
            self.over, self.result = True, "game-over"
            self.r, self.c, self.vr, self.vc = 8, nc, vr, vc
            self.step_n += 1
            return "game-over"
        self.r, self.c, self.vr, self.vc = nr, nc, vr, vc
        self.step_n += 1
        if not self.bricks:
            self.over, self.result = True, "cleared"
            return "cleared"
        return ev

    def ascii(self):
        g = [["#" if (r in (0, 9) or c in (0, 9)) else "." for c in range(10)] for r in range(10)]
        for b in self.bricks:
            g[b // 10][b % 10] = "B"
        for k in range(PADDLE_W):
            g[PADDLE_ROW][self.paddle + k] = "="
        g[self.r][self.c] = "o"
        return ["".join(row) for row in g]


def catch_schedule(env, horizon):
    """The ball path depends on the paddle only at a catch, and a catch always bounces the
    same way. Simulate an always-catching paddle and record, per future step, the column
    the paddle must cover (or None)."""
    e = env.copy()
    needs = []
    while len(needs) < horizon and not e.over:
        r, c, vr, vc = e.r, e.c, e.vr, e.vc
        nr, nc = r + vr, c + vc
        if nc <= 0 or nc >= 9:
            vc = -vc
            nc = c + vc
        if nr <= 0:
            vr = -vr
            nr = r + vr
        if nr * 10 + nc in e.bricks:
            vr = -vr
            nr = r + vr
        need = nc if nr == PADDLE_ROW else None
        saved = e.paddle
        if need is not None:
            e.paddle = min(nc, 7)
        e.step(0)
        e.paddle = saved
        needs.append(need)
    return needs


def action_values(env, horizon=STEP_CAP):
    """Exact oracle. For each action, the maximum number of further steps the game can
    survive (capped at the horizon or the step that clears the board)."""
    needs = catch_schedule(env, horizon)
    T = len(needs)
    V = np.zeros((T + 1, 9), dtype=np.int32)
    for t in range(T - 1, -1, -1):
        n = needs[t]
        for p in range(1, 8):
            best = 0
            for q in (p, max(1, p - 1), min(7, p + 1)):
                val = 1 if (n is not None and not (q <= n < q + PADDLE_W)) else 1 + int(V[t + 1, q])
                if val > best:
                    best = val
            V[t, p] = best
    p = env.paddle
    vals = []
    for a in range(5):
        q = max(1, p - 1) if a == 3 else (min(7, p + 1) if a == 4 else p)
        n = needs[0] if needs else None
        if n is not None and not (q <= n < q + PADDLE_W):
            vals.append(1)
        else:
            vals.append(1 + (int(V[1, q]) if T > 0 else 0))
    return vals


# ============================== policy ==============================
def load_weights(path):
    raw = json.load(open(path))
    w = {k: np.asarray(raw[k], dtype=np.float64) for k in KEYS}
    for k in KEYS:
        if w[k].shape != SHAPES[k] or not np.isfinite(w[k]).all():
            raise ValueError(f"Invalid tensor {k}")
    return w


def dump_weights(w, path):
    json.dump({k: w[k].tolist() for k in KEYS}, open(path, "w"))


def fingerprint(w):
    d = hashlib.sha256()
    for k in KEYS:
        d.update(k.encode())
        d.update(np.ascontiguousarray(w[k], dtype="<f8").tobytes())
    return d.hexdigest()


class Net:
    """Forward pass in float64, the same arithmetic as forward() in main.js."""

    def __init__(self, w):
        self.w = w
        self.base = w["b1"] + w["W1"][WALL_IDX].sum(0)

    def hidden(self, env):
        w = self.w
        h1 = np.tanh(self.base + w["W1"][env.active()].sum(0))
        h2 = np.tanh(h1 @ w["W2"] + w["b2"])
        return h1, h2

    def logits(self, env):
        _, h2 = self.hidden(env)
        return h2 @ self.w["W3"] + self.w["b3"]


def softmax(z):
    p = np.exp(z - z.max())
    return p / p.sum()


def play(net, seed=None, start=None, mode="sampled", cap=STEP_CAP):
    """One episode. Sampled mode draws the start and one uniform per step from the seed, so a
    baseline and a candidate that share a seed share the start and the random numbers."""
    if start is None:
        rng = np.random.default_rng(seed)
        c = 2 + int(rng.integers(0, 5))
        vc = -1 if rng.random() < 0.5 else 1
    else:
        rng = None
        c, vc = start
    e = Env(ball_c=c, vc=vc)
    while not e.over and e.step_n < cap:
        z = net.logits(e)
        if mode == "greedy":
            a = int(z.argmax())
        else:
            a = int(min(4, np.searchsorted(np.cumsum(softmax(z)), rng.random(), side="right")))
        e.step(a)
    return e.score, e.step_n, (e.result or "cap")


def summarize(rows):
    bricks = np.array([r[0] for r in rows], dtype=float)
    lost20 = sum(1 for r in rows if r[2] == "game-over" and r[1] < 20)
    return {"episodes": len(rows), "mean_bricks": float(bricks.mean()),
            "mean_steps": float(np.mean([r[1] for r in rows])),
            "pct_past_step_20": 100.0 * (1 - lost20 / len(rows)),
            "pct_cleared": 100.0 * sum(1 for r in rows if r[2] == "cleared") / len(rows)}


def greedy_report(net):
    rows = [play(net, start=s, mode="greedy") for s in STARTS]
    out = summarize(rows)
    out["bricks_per_start"] = [int(r[0]) for r in rows]
    out["result_per_start"] = [r[2] for r in rows]
    return out


def comparison(before, after, seeds, keep_returns=True):
    nb, na = Net(before), Net(after)
    rb = [play(nb, seed=s) for s in seeds]
    ra = [play(na, seed=s) for s in seeds]
    delta = np.array([a[0] - b[0] for a, b in zip(ra, rb)], dtype=float)
    se = float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else 0.0
    out = {"episodes": len(delta), "seed_start": int(seeds[0]), "seed_end": int(seeds[-1]),
           "baseline": summarize(rb), "candidate": summarize(ra),
           "gain": float(delta.mean()), "paired_standard_error": se,
           "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()), "ties": int((delta == 0).sum()),
           "greedy_baseline": greedy_report(nb), "greedy_candidate": greedy_report(na)}
    if keep_returns:
        out["baseline_bricks"] = [int(r[0]) for r in rb]
        out["candidate_bricks"] = [int(r[0]) for r in ra]
    return out


def passes_gate(report, changed):
    return bool(changed > 0 and report["gain"] > GAIN_THRESHOLD
                and report["gain"] - 2.0 * report["paired_standard_error"] > 0
                and report["greedy_candidate"]["mean_bricks"] >= report["greedy_baseline"]["mean_bricks"])


# ============================== data-only edits ==============================
def apply_edits(base, edits, max_edits=MAX_EDITS):
    """Scalar assignments only. Never evaluates code or expressions.
    Each edit: {"tensor": name, "index": [i] or [i, j], and exactly one of "value" or "delta"}."""
    if not isinstance(edits, list):
        raise ValueError("edits must be a JSON list")
    if not 1 <= len(edits) <= max_edits:
        raise ValueError(f"Received {len(edits)} edits; a patch needs 1 to {max_edits} scalar edits.")
    w = {k: v.copy() for k, v in base.items()}
    seen, resolved = set(), []
    for e in edits:
        if not isinstance(e, dict) or not ({"tensor", "index"} <= set(e)) or \
                len(set(e) & {"value", "delta"}) != 1 or set(e) - {"tensor", "index", "value", "delta"}:
            raise ValueError("Each edit needs tensor, index and exactly one of value or delta")
        name, idx = e["tensor"], e["index"]
        if not isinstance(name, str) or name not in SHAPES or not isinstance(idx, list):
            raise ValueError("Unknown tensor or invalid index")
        shape = SHAPES[name]
        if len(idx) != len(shape) or any(type(i) is not int or not 0 <= i < n for i, n in zip(idx, shape)):
            raise ValueError(f"Out-of-bounds index {idx} for {name}, shape {list(shape)} (zero-based)")
        num = e.get("value", e.get("delta"))
        if type(num) not in (int, float) or not np.isfinite(num):
            raise ValueError("value/delta must be a finite number")
        key = (name, tuple(idx))
        if key in seen:
            raise ValueError(f"Duplicate edit for {name}{idx}")
        seen.add(key)
        old = float(w[name][tuple(idx)])
        new = float(num) if "value" in e else old + float(num)
        if abs(new) > VALUE_LIMIT:
            raise ValueError(f"Resulting value for {name}{idx} is outside [-{VALUE_LIMIT:g}, {VALUE_LIMIT:g}]")
        w[name][tuple(idx)] = new
        resolved.append({"tensor": name, "index": idx, "old": old, "value": new})
    changed = sum(int(np.count_nonzero(w[k] != base[k])) for k in KEYS)
    return w, resolved, changed


# ============================== failure mining ==============================
def mine(w, round_index, probe_limit=PROBE_LIMIT):
    """Play the incumbent and grade each visited state with the oracle. A state is 'decisive'
    when at least one action shortens the survivable horizon. Returns (failures, probe)."""
    net = Net(w)
    seen = {}

    def visit(e):
        k = e.key()
        rec = seen.get(k)
        if rec is None:
            if len(seen) >= probe_limit:
                return
            vals = action_values(e)
            rec = seen[k] = {"env": e.copy(), "vals": vals, "count": 0}
        rec["count"] += 1

    for start in STARTS:
        e = Env(ball_c=start[0], vc=start[1])
        while not e.over and e.step_n < STEP_CAP:
            visit(e)
            e.step(int(net.logits(e).argmax()))
    for seed in mine_seeds(round_index):
        rng = np.random.default_rng(seed)
        c = 2 + int(rng.integers(0, 5))
        vc = -1 if rng.random() < 0.5 else 1
        e = Env(ball_c=c, vc=vc)
        while not e.over and e.step_n < STEP_CAP:
            visit(e)
            a = int(min(4, np.searchsorted(np.cumsum(softmax(net.logits(e))), rng.random(), side="right")))
            e.step(a)
    probe = []
    for rec in seen.values():
        vals = rec["vals"]
        best = max(vals)
        safe = [a for a in range(5) if vals[a] == best]
        h1, h2 = net.hidden(rec["env"])
        probe.append({"env": rec["env"], "vals": vals, "safe": safe, "count": rec["count"],
                      "decisive": len(safe) < 5, "h2": h2})
    failures = []
    for p in probe:
        if not p["decisive"]:
            continue
        z = h2z(p["h2"], w)
        pr = softmax(z)
        unsafe = float(sum(pr[a] for a in range(5) if a not in p["safe"]))
        failures.append((unsafe * p["count"], unsafe, p))
    failures.sort(key=lambda t: -t[0])
    top = []
    for _, unsafe, p in failures[:8]:
        top.append(dict(p, unsafe_mass=unsafe))
    return top, probe


def h2z(h2, w):
    return h2 @ w["W3"] + w["b3"]


def probe_stats(w, probe):
    """Weighted over the incumbent's visited decisive states: how much probability the policy
    puts on losing actions, and how often its top action is a losing one."""
    net = Net(w)
    tot = mass = wrong = 0.0
    for p in probe:
        if not p["decisive"]:
            continue
        z = net.logits(p["env"])
        pr = softmax(z)
        tot += p["count"]
        mass += p["count"] * float(sum(pr[a] for a in range(5) if a not in p["safe"]))
        wrong += p["count"] * (int(z.argmax()) not in p["safe"])
    return {"decisive_state_visits": int(tot),
            "mean_unsafe_probability": mass / tot if tot else 0.0,
            "top_action_unsafe_rate": wrong / tot if tot else 0.0}


# ============================== editor tool session ==============================
TOOLS = [
    {"type": "function", "function": {
        "name": "get_overview",
        "description": "Game rules, network layout, incumbent practice scores, remaining budget, and the list of mined failure states.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "inspect_failure",
        "description": "One mined failure state: board, action probabilities, which actions are safe, the hidden vector h2, and the exact per-hidden-unit contributions to the losing logit gap.",
        "parameters": {"type": "object", "properties": {"failure_id": {"type": "integer"}}, "required": ["failure_id"]}}},
    {"type": "function", "function": {
        "name": "read_weights",
        "description": "Read incumbent weights. W3, b1, b2, b3 return whole. For W1 and W2 give a row (inputs to all units) or a col (all inputs to one unit).",
        "parameters": {"type": "object", "properties": {
            "tensor": {"type": "string", "enum": list(KEYS)}, "row": {"type": "integer"}, "col": {"type": "integer"}},
            "required": ["tensor"]}}},
    {"type": "function", "function": {
        "name": "draft_readout_edit",
        "description": "Calculator: closed-form W3 edit that moves one failure state's logit gap to +margin for the safe action, with a penalty (protect) on changing logits at other visited states. Returns a draft_id plus the deltas. Use the draft_id in test_patch or submit_patch; you can scale drafts, add several together, and add your own edits. It is a draft, not a verdict.",
        "parameters": {"type": "object", "properties": {
            "failure_id": {"type": "integer"}, "margin": {"type": "number"},
            "protect": {"type": "number", "description": "0 = minimal-norm edit; larger protects other states more (try 1 to 1000)"},
            "max_assignments": {"type": "integer", "description": "even number, 2 to 64"}},
            "required": ["failure_id"]}}},
    {"type": "function", "function": {
        "name": "test_patch",
        "description": "Practice check of a patch on practice seeds only. The patch is the sum of the scaled drafts plus your own edits (at most 64 different cells in total). Reports bricks before/after, greedy play on the 10 starts, and which mined failures are fixed. The first patch that qualifies is submitted automatically.",
        "parameters": {"type": "object", "properties": {
            "edits": {"type": "array", "items": {"type": "object"}, "description": "your own scalar edits: {tensor, index, value} or {tensor, index, delta}"},
            "drafts": {"type": "array", "items": {"type": "object"}, "description": "list of {draft_id, scale}; scale defaults to 1"}}}}},
    {"type": "function", "function": {
        "name": "submit_patch",
        "description": "Final action for this round: commit a patch for independent verification on fresh seeds.",
        "parameters": {"type": "object", "properties": {
            "edits": {"type": "array", "items": {"type": "object"}},
            "drafts": {"type": "array", "items": {"type": "object"}, "description": "list of {draft_id, scale}"},
            "diagnosis": {"type": "string", "description": "one or two sentences: what was wrong and what the patch changes"}},
            "required": ["diagnosis"]}}},
]

SYSTEM_PROMPT = """You are the weight editor in a repair loop for a small neural network that plays Breakout.

THE GAME (10x10 grid). Walls on the border. 24 bricks on rows 1-3, columns 1-8. The paddle is 2 cells
wide on row 8. One ball moves diagonally, one cell per step. The ball bounces off walls, bricks and the
paddle. If the ball passes the paddle the game ends. +1 per brick. There is no step limit in the real
game; evaluation stops at 600 steps.

THE NETWORK (17,253 numbers, trained with PPO, and NOT trained on exactly this game).
  h1 = tanh(x @ W1 + b1); h2 = tanh(h1 @ W2 + b2); logits = h2 @ W3 + b3
  x has 500 entries: index (row*10+col)*5+channel. Channels: 0 paddle, 1 ball, 2 bricks, 3 walls,
  4 previous frame (ball and paddle one step ago, so the network can see velocity).
  Actions: 0 no-op, 1 up, 2 down, 3 left, 4 right. Only left and right move the paddle.
  The page plays by SAMPLING from softmax(logits), so probability on a losing action costs games.

YOUR JOB. Propose a patch of at most 64 scalar edits that makes the policy break more bricks.
Edit format: {"tensor":"W3","index":[row,col],"value":x} sets a number; use "delta" in place of "value"
to add to the current number. Indices are zero-based.

HOW YOU ARE JUDGED. An independent verifier compares your patch with the current weights on 512 fresh
games you never see, with matched random numbers. It promotes the patch only if:
  mean gain in bricks > 0.10, and gain - 2*paired_standard_error > 0, and greedy play on the 10
  possible starts does not get worse. If the patch fails, the weights stay as they are.

TOOLS. get_overview, inspect_failure, read_weights, draft_readout_edit, test_patch, submit_patch.
draft_readout_edit is a calculator for readout (W3) edits. A patch can be the sum of scaled drafts
plus your own edits to any tensor (W1, b1, W2, b2, W3, b3). You decide what to target and combine.
test_patch runs practice games only. The first practice patch that qualifies is submitted for you.
You have a limited number of turns and practice tests. Work with the tools: do not write long
essays. If nothing qualifies, submit your best tested patch before the budget ends; an unsubmitted
round changes nothing. A rejected patch is a valid result."""


class Session:
    """State behind the editor's tools. Holds only practice seeds; the promotion and audit
    seeds are used by the verifier after editing has ended."""

    def __init__(self, incumbent, round_index, history, max_tests=20):
        self.w = incumbent
        self.round = round_index
        self.history = history
        self.net = Net(incumbent)
        self.failures, self.probe = mine(incumbent, round_index)
        self.seeds = practice_seeds(round_index)
        self.base_rows = [play(self.net, seed=s) for s in self.seeds]
        self.base_greedy = greedy_report(self.net)
        self.base_probe = probe_stats(incumbent, self.probe)
        self.tests_left = max_tests
        self.final = None           # {"edits", "diagnosis", "source"}
        self.best = None
        self.calls = []
        self.drafts = []
        self.tested = 0

    # ---- tools ----
    def get_overview(self):
        fl = []
        for i, f in enumerate(self.failures):
            z = h2z(f["h2"], self.w)
            fl.append({"failure_id": i, "visits": f["count"], "unsafe_probability": round(f["unsafe_mass"], 3),
                       "top_action": ACTIONS[int(z.argmax())], "safe_actions": [ACTIONS[a] for a in f["safe"]],
                       "step_in_game": f["env"].step_n})
        return {"round": self.round, "shapes": {k: list(v) for k, v in SHAPES.items()},
                "practice": dict(summarize(self.base_rows), games=len(self.seeds)),
                "greedy_bricks_per_start": self.base_greedy["bricks_per_start"],
                "on_visited_decisive_states": {k: round(v, 4) if isinstance(v, float) else v
                                               for k, v in self.base_probe.items()},
                "failures": fl, "practice_tests_left": self.tests_left, "max_edits": MAX_EDITS,
                "previous_rounds": self.history,
                "b3": [round(float(v), 4) for v in self.w["b3"]]}

    def _failure(self, i):
        if type(i) is not int or not 0 <= i < len(self.failures):
            raise ValueError(f"failure_id must be 0..{len(self.failures) - 1}")
        return self.failures[i]

    def _pair(self, f):
        z = h2z(f["h2"], self.w)
        unsafe = [a for a in range(5) if a not in f["safe"]]
        wrong = max(unsafe, key=lambda a: z[a])
        save = max(f["safe"], key=lambda a: z[a])
        return z, wrong, save

    def inspect_failure(self, failure_id):
        f = self._failure(failure_id)
        e = f["env"]
        z, wrong, save = self._pair(f)
        needs = catch_schedule(e, 40)
        nxt = next(((t + 1, n) for t, n in enumerate(needs) if n is not None), None)
        contrib = f["h2"] * (self.w["W3"][:, wrong] - self.w["W3"][:, save])
        order = np.argsort(-np.abs(contrib))[:8]
        return {"board": e.ascii(), "legend": "# wall, B brick, o ball, = paddle",
                "ball": {"row": e.r, "col": e.c, "d_row": e.vr, "d_col": e.vc},
                "paddle_cols": [e.paddle, e.paddle + 1], "step_in_game": e.step_n, "visits": f["count"],
                "next_catch": None if nxt is None else {"in_steps": nxt[0], "ball_arrives_at_col": nxt[1],
                                                        "note": "one paddle cell must be on this column at that step"},
                "probabilities": {ACTIONS[a]: round(float(p), 4) for a, p in enumerate(softmax(z))},
                "logits": [round(float(v), 4) for v in z],
                "max_steps_survivable_per_action": {ACTIONS[a]: int(v) for a, v in enumerate(f["vals"])},
                "safe_actions": [ACTIONS[a] for a in f["safe"]],
                "worst_pair": {"wrong_action": wrong, "safe_action": save,
                               "logit_gap_wrong_minus_safe": round(float(z[wrong] - z[save]), 4),
                               "bias_part": round(float(self.w["b3"][wrong] - self.w["b3"][save]), 4)},
                "top_unit_contributions_to_gap": [
                    {"unit": int(j), "h2": round(float(f["h2"][j]), 4),
                     "W3_wrong": round(float(self.w["W3"][j, wrong]), 4),
                     "W3_safe": round(float(self.w["W3"][j, save]), 4),
                     "contribution": round(float(contrib[j]), 4)} for j in order],
                "h2": [round(float(v), 4) for v in f["h2"]]}

    def read_weights(self, tensor, row=None, col=None):
        if tensor not in SHAPES:
            raise ValueError("Unknown tensor")
        a = self.w[tensor]
        if tensor in ("W1", "W2"):
            if (row is None) == (col is None):
                raise ValueError(f"For {tensor} give exactly one of row or col")
            if row is not None:
                if type(row) is not int or not 0 <= row < a.shape[0]:
                    raise ValueError("row out of range")
                a = a[row]
            else:
                if type(col) is not int or not 0 <= col < a.shape[1]:
                    raise ValueError("col out of range")
                a = a[:, col]
        return {"tensor": tensor, "row": row, "col": col, "shape": list(a.shape),
                "values": np.round(a, 4).tolist()}

    def draft_readout_edit(self, failure_id, margin=1.0, protect=100.0, max_assignments=64):
        f = self._failure(failure_id)
        if type(margin) not in (int, float) or not 0 < margin <= 20:
            raise ValueError("margin must be in (0, 20]")
        if type(protect) not in (int, float) or not 0 <= protect <= 1e6:
            raise ValueError("protect must be in [0, 1e6]")
        if type(max_assignments) is not int or not 2 <= max_assignments <= MAX_EDITS or max_assignments % 2:
            raise ValueError("max_assignments must be an even number from 2 to 64")
        z, wrong, save = self._pair(f)
        h = f["h2"]
        H = np.array([p["h2"] for p in self.probe])
        cnt = np.array([p["count"] for p in self.probe], dtype=float)
        G = (H * cnt[:, None]).T @ H / cnt.sum()
        d = np.linalg.solve(np.eye(32) + protect * G, h)
        k = max_assignments // 2
        keep = np.argsort(-np.abs(d * h))[:k]
        mask = np.zeros(32, bool)
        mask[keep] = True
        d = np.where(mask, d, 0.0)
        need = float(z[wrong] - z[save]) + float(margin)
        denom = 2.0 * float(d @ h)
        if abs(denom) < 1e-9:
            raise ValueError("Degenerate direction; try another failure or protect value")
        c = need / denom
        units = [int(j) for j in np.nonzero(mask)[0]]
        cells = {}
        for j in units:
            cells[("W3", (j, int(wrong)))] = float(-c * d[j])
            cells[("W3", (j, int(save)))] = float(c * d[j])
        self.drafts.append(cells)
        return {"draft_id": len(self.drafts) - 1, "failure_id": failure_id, "wrong_action": wrong, "safe_action": save,
                "gap_before": round(float(z[wrong] - z[save]), 4), "gap_after_predicted": round(-float(margin), 4),
                "edit_l2": round(float(np.sqrt(2) * abs(c) * np.linalg.norm(d)), 4), "assignments": len(cells),
                "units": units, "delta_on_W3_safe_column": [round(float(c * d[j]), 5) for j in units],
                "note": "The delta on the wrong-action column is the negative of the delta on the safe column. "
                        "Draft only: test_patch measures the real effect on play."}

    def _compose(self, edits=None, drafts=None):
        """Patch = sum of scaled calculator drafts + the editor's own edits, as canonical edits."""
        edits = [] if edits is None else edits
        drafts = [] if drafts is None else drafts
        if not isinstance(edits, list) or not isinstance(drafts, list):
            raise ValueError("edits and drafts must be lists")
        if not edits and not drafts:
            raise ValueError("Give edits, drafts, or both")
        cells, used = {}, []
        for dr in drafts:
            if not isinstance(dr, dict) or type(dr.get("draft_id")) is not int or not 0 <= dr["draft_id"] < len(self.drafts):
                raise ValueError("Each draft needs a valid integer draft_id")
            scale = dr.get("scale", 1.0)
            if type(scale) not in (int, float) or not np.isfinite(scale) or abs(scale) > 100:
                raise ValueError("scale must be a finite number")
            used.append({"draft_id": dr["draft_id"], "scale": float(scale)})
            for key, delta in self.drafts[dr["draft_id"]].items():
                cells[key] = cells.get(key, 0.0) + float(scale) * delta
        out, own = [], 0
        for e in edits:
            if not isinstance(e, dict) or not isinstance(e.get("index"), list) or not isinstance(e.get("tensor"), str):
                raise ValueError("Each edit needs tensor, index and exactly one of value or delta")
            try:
                key = (e["tensor"], tuple(e["index"]))
            except TypeError:
                raise ValueError("index must be a list of integers")
            own += 1
            if key in cells:
                if "delta" not in e or type(e["delta"]) not in (int, float):
                    raise ValueError(f"{e['tensor']}{e['index']} is also in a draft; use a numeric delta there")
                cells[key] += float(e["delta"])
            else:
                out.append(e)
        out = [{"tensor": k[0], "index": list(k[1]), "delta": v} for k, v in cells.items()] + out
        return out, {"drafts_used": used, "own_edits": own}

    def _measure(self, edits):
        cand, resolved, changed = apply_edits(self.w, edits)
        if changed == 0:
            raise ValueError("The patch changes no parameter")
        net = Net(cand)
        rows = [play(net, seed=s) for s in self.seeds]
        delta = np.array([a[0] - b[0] for a, b in zip(rows, self.base_rows)], dtype=float)
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        greedy = greedy_report(net)
        fixed = [i for i, f in enumerate(self.failures) if int(net.logits(f["env"]).argmax()) in f["safe"]]
        gain = float(delta.mean())
        qualifies = bool(gain > GAIN_THRESHOLD and gain - 2 * se > 0
                         and greedy["mean_bricks"] >= self.base_greedy["mean_bricks"])
        return {"valid": True, "changed_parameters": changed,
                "practice": {"games": len(self.seeds), "baseline_mean_bricks": summarize(self.base_rows)["mean_bricks"],
                             "candidate_mean_bricks": summarize(rows)["mean_bricks"], "gain": round(gain, 4),
                             "paired_standard_error": round(se, 4),
                             "pct_past_step_20_before": summarize(self.base_rows)["pct_past_step_20"],
                             "pct_past_step_20_after": summarize(rows)["pct_past_step_20"],
                             "pct_cleared_after": summarize(rows)["pct_cleared"]},
                "greedy": {"bricks_per_start_before": self.base_greedy["bricks_per_start"],
                           "bricks_per_start_after": greedy["bricks_per_start"],
                           "mean_before": self.base_greedy["mean_bricks"], "mean_after": greedy["mean_bricks"]},
                "mined_failures_fixed": fixed,
                "on_visited_decisive_states_after": {k: round(v, 4) if isinstance(v, float) else v
                                                     for k, v in probe_stats(cand, self.probe).items()},
                "qualifies": qualifies}

    def test_patch(self, edits=None, drafts=None):
        if self.tests_left <= 0:
            return {"valid": False, "error": "No practice tests left. Call submit_patch with your best tested patch.",
                    "best_tested_patch": None if self.best is None else self.best["request"]}
        try:
            composed, parts = self._compose(edits, drafts)
            out = self._measure(composed)
        except (ValueError, TypeError) as exc:
            return {"valid": False, "error": str(exc), "practice_tests_left": self.tests_left,
                    "note": "An invalid patch does not use up a practice test."}
        self.tests_left -= 1
        out["practice_tests_left"] = self.tests_left
        self.tested += 1
        if self.best is None or out["practice"]["gain"] > self.best["gain"]:
            self.best = {"request": {"edits": edits or [], "drafts": drafts or []}, "gain": out["practice"]["gain"],
                         "greedy_mean_after": out["greedy"]["mean_after"]}
        if out["qualifies"]:
            self.final = dict(parts, edits=composed, source="auto",
                              diagnosis="(automatic submission of the first qualifying practice patch)")
            out["submitted"] = "This patch qualified on practice and is now submitted. Editing has ended."
        return out

    def submit_patch(self, diagnosis="", edits=None, drafts=None):
        composed, parts = self._compose(edits, drafts)
        _, _, changed = apply_edits(self.w, composed)  # validate before accepting the final action
        if changed == 0:
            raise ValueError("The patch changes no parameter")
        self.final = dict(parts, edits=composed, source="editor", diagnosis=str(diagnosis)[:4000])
        return {"submitted": True, "note": "Editing has ended. The verifier now tests the patch on fresh seeds."}

    def dispatch(self, name, args):
        t0 = time.time()
        try:
            if name not in {t["function"]["name"] for t in TOOLS}:
                raise ValueError(f"Unknown tool {name}")
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must be a JSON object")
            out = getattr(self, name)(**args)
        except (ValueError, TypeError) as exc:
            out = {"error": str(exc)}
        self.calls.append({"tool": name, "ok": "error" not in out, "seconds": round(time.time() - t0, 3)})
        return out


# ============================== editors ==============================
class BudgetExceeded(Exception):
    pass


class HFEditor:
    """Chat completions through Hugging Face Inference Providers (OpenAI-compatible router)."""
    URL = "https://router.huggingface.co/v1/chat/completions"

    def __init__(self, models, token, cost_cap_usd, max_tokens=6000):
        self.models, self.token, self.cap, self.max_tokens = list(models), token, cost_cap_usd, max_tokens
        self.cost = 0.0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        self.providers = {}
        self.strip_reasoning = False

    def _clean(self, messages):
        if not self.strip_reasoning:
            return messages
        return [{k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name")}
                for m in messages]

    def chat(self, messages, tools):
        import requests
        if self.cost >= self.cap:
            raise BudgetExceeded(f"Inference cost cap of ${self.cap:.2f} reached")
        last = None
        while self.models:
            model = self.models[0]
            for attempt in range(5):
                try:
                    r = requests.post(self.URL, timeout=600, headers={"Authorization": f"Bearer {self.token}"},
                                      json={"model": model, "messages": self._clean(messages), "tools": tools,
                                            "tool_choice": "auto", "max_tokens": self.max_tokens})
                except requests.RequestException as exc:
                    last = repr(exc)[:300]
                    time.sleep(5 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    j = r.json()
                    if not j.get("choices"):
                        last = json.dumps(j)[:300]
                        time.sleep(5 * (attempt + 1))
                        continue
                    u = j.get("usage") or {}
                    self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                    self.usage["completion_tokens"] += u.get("completion_tokens", 0)
                    self.usage["calls"] += 1
                    self.cost += float(u.get("cost") or 0.0)
                    prov = j.get("provider") or "unknown"
                    self.providers[prov] = self.providers.get(prov, 0) + 1
                    return j["choices"][0]["message"], {"model": model, "provider": prov, "usage": u}
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 422) and not self.strip_reasoning:
                    self.strip_reasoning = True   # some providers reject reasoning fields in history
                    continue
                if r.status_code in (400, 401, 403, 404, 422):
                    break
                time.sleep(min(60, 5 * 2 ** attempt))
            print(f"[editor] giving up on {model}: {last}", flush=True)
            self.models.pop(0)
        raise RuntimeError(f"All editor endpoints failed: {last}")


class ScriptedEditor:
    """Offline stand-in used by the tests and the dry run. It is NOT an LLM: it walks a fixed
    list of tool calls. Results from it are never reported as LLM results."""
    cost = 0.0
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    providers = {"scripted": 0}

    def __init__(self, plan=None):
        self.plan = plan
        self.i = 0
        self.last = self.draft = self.tested = self.best = None

    def default_plan(self):
        steps = [("get_overview", {})]
        for fid in (0, 1, 2):
            for protect in (100.0, 10.0):
                steps.append(("inspect_failure", {"failure_id": fid}))
                steps.append(("draft_readout_edit", {"failure_id": fid, "margin": 1.0, "protect": protect}))
                steps.append(("test_patch", "LAST_DRAFT"))
        steps.append(("submit_patch", "BEST"))
        return steps

    def chat(self, messages, tools):
        if self.plan is None:
            self.plan = self.default_plan()
        if len(messages) == 2:      # a new round starts a new conversation
            self.i = 0
            self.last = self.draft = self.tested = self.best = None
        for m in reversed(messages):
            if m["role"] == "tool":
                try:
                    self.last = json.loads(m["content"])
                except ValueError:
                    pass
                if isinstance(self.last, dict) and "draft_id" in self.last:
                    self.draft = [{"draft_id": self.last["draft_id"], "scale": 1.0}]
                if isinstance(self.last, dict) and self.last.get("valid") and \
                        (self.best is None or self.last["practice"]["gain"] > self.best[0]):
                    self.best = (self.last["practice"]["gain"], self.tested)
                break
        name, args = self.plan[min(self.i, len(self.plan) - 1)]
        self.i += 1
        if args == "LAST_DRAFT":
            args = {"drafts": self.draft}
            self.tested = self.draft
        elif args == "BEST":
            args = {"drafts": self.best[1] if self.best else self.draft, "diagnosis": "scripted"}
        msg = {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{self.i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
        return msg, {"model": "scripted", "provider": "scripted", "usage": {}}


def run_editor(editor, session, max_turns=30, wall_seconds=2400):
    """Tool loop. Ends when a patch is submitted, or when a budget ends (then no submission)."""
    user = ("Round %d. Start with get_overview. Then inspect failures, test patches, and submit. "
            "Previous rounds are listed in the overview." % session.round)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    meta, stop, nudges, t0 = [], "turn_limit", 0, time.time()
    for turn in range(max_turns):
        if time.time() - t0 > wall_seconds:
            stop = "wall_clock_limit"
            break
        try:
            msg, info = editor.chat(messages, TOOLS)
        except BudgetExceeded as exc:
            stop = "cost_cap: " + str(exc)
            break
        except RuntimeError as exc:
            stop = "provider_error: " + str(exc)[:300]
            break
        meta.append(info)
        keep = {k: v for k, v in msg.items() if v is not None and k in
                ("role", "content", "tool_calls", "reasoning_content", "reasoning", "reasoning_details")}
        keep.setdefault("role", "assistant")
        keep.setdefault("content", "")
        messages.append(keep)
        calls = msg.get("tool_calls") or []
        if not calls:
            nudges += 1
            if nudges > 3:
                stop = "no_tool_calls"
                break
            left = max_turns - turn - 1
            messages.append({"role": "user", "content":
                             f"Use a tool now. {left} turns and {session.tests_left} practice tests are left. "
                             "Finish with submit_patch."})
            continue
        for tc in calls:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = None
            out = session.dispatch(fn.get("name"), args) if session.final is None else \
                {"error": "Editing has already ended."}
            brief = {k: out[k] for k in ("error", "qualifies", "draft_id", "failure_id", "submitted") if k in out}
            if isinstance(out.get("practice"), dict) and "gain" in out["practice"]:
                brief.update(gain=out["practice"]["gain"], se=out["practice"]["paired_standard_error"],
                             greedy=out["greedy"]["mean_after"], changed=out["changed_parameters"])
            print(f"[editor r{session.round} t{turn}] {fn.get('name')} {json.dumps(brief)[:300]} "
                  f"cost=${getattr(editor, 'cost', 0.0):.3f}", flush=True)
            messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": json.dumps(out)})
        if session.final is not None:
            stop = "submitted"
            break
        if turn == max_turns - 4:
            messages.append({"role": "user", "content": "3 turns left. Submit your best tested patch now with submit_patch."})
    return {"messages": messages, "calls_meta": meta, "stop_reason": stop, "seconds": round(time.time() - t0, 1)}


# ============================== verifier and controller ==============================
def verify_round(incumbent, submission, round_index):
    report = {"round_index": round_index, "incumbent_hash": fingerprint(incumbent), "submitted": submission is not None,
              "valid": False, "accepted": False, "gate_rule": GATE_RULE, "verifier": f"trained-loop@{VERSION}"}
    candidate = incumbent
    if submission is not None:
        try:
            candidate, resolved, changed = apply_edits(incumbent, submission["edits"])
            gate = comparison(incumbent, candidate, promotion_seeds(round_index))
            report.update(valid=True, changed_parameters=changed, resolved_edits=resolved,
                          candidate_hash=fingerprint(candidate), gate=gate, accepted=passes_gate(gate, changed))
        except (ValueError, TypeError) as exc:
            report["error"] = str(exc)
    selected = candidate if report["accepted"] else incumbent
    report["selected_hash"] = fingerprint(selected)
    return report, selected


def history_entry(report, submission, stop_reason):
    h = {"round": report["round_index"], "editor_stop_reason": stop_reason, "submitted": report["submitted"],
         "accepted": report["accepted"]}
    if report.get("valid"):
        g = report["gate"]
        h.update(changed_parameters=report["changed_parameters"], gain=round(g["gain"], 4),
                 paired_standard_error=round(g["paired_standard_error"], 4),
                 greedy_mean_before=g["greedy_baseline"]["mean_bricks"],
                 greedy_mean_after=g["greedy_candidate"]["mean_bricks"],
                 tensors_edited=sorted({e["tensor"] for e in report["resolved_edits"]}),
                 drafts_used=(submission or {}).get("drafts_used", []), own_edits=(submission or {}).get("own_edits", 0),
                 submission_source=(submission or {}).get("source", ""),
                 diagnosis=(submission or {}).get("diagnosis", "")[:500])
    elif "error" in report:
        h["error"] = report["error"]
    return h


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)


def run_loop(original, editor, out_dir, rounds=3, max_turns=30, max_tests=20, publish=None, editor_label="unknown"):
    plan = {"version": VERSION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "original_hash": fingerprint(original), "rounds": rounds, "editor": editor_label,
            "code": os.environ.get("LOOP_CODE_REF", "local"), "inference_cost_cap_usd": getattr(editor, "cap", None),
            "max_editor_turns_per_round": max_turns, "max_practice_tests_per_round": max_tests,
            "editor_wall_clock_seconds_per_round": 2400,
            "no_submission_rule": "if the editor ends a round without a submission, nothing is submitted",
            "max_edits_per_patch": MAX_EDITS, "step_cap": STEP_CAP, "gate_rule": GATE_RULE,
            "seeds": {"mining": "20000+1000*round .. +119", "practice": "40000+128*round .. +127",
                      "promotion": "60000+512*round .. +511", "final_audit": "90000..91023"},
            "auto_submit": "first practice patch with gain>0.10, gain-2*SE>0 and no greedy regression",
            "final_audit": "original vs selected on audit seeds; never used for promotion, never shown to the editor",
            "physics": "exact port of src/main.js (2-cell paddle), HarleyCoops/breakout-policy-visualizer"}
    write(f"{out_dir}/plan.json", plan)
    try:    # keep the exact code that ran next to its records
        import shutil
        os.makedirs(f"{out_dir}/code", exist_ok=True)
        shutil.copyfile(os.path.abspath(__file__), f"{out_dir}/code/trained_loop.py")
    except OSError:
        pass
    if publish:
        publish("Freeze run plan before any editing")
    incumbent, history, summary_rounds = original, [], []
    for r in range(rounds):
        print(f"[round {r}] mining failures on incumbent {fingerprint(incumbent)[:12]}", flush=True)
        session = Session(incumbent, r, list(history), max_tests=max_tests)
        d = f"{out_dir}/round-{r:02d}"
        os.makedirs(d, exist_ok=True)
        dump_weights(incumbent, f"{d}/incumbent-weights.json")
        write(f"{d}/failures.json", {"incumbent_hash": fingerprint(incumbent), "overview": session.get_overview(),
                                     "details": [session.inspect_failure(i) for i in range(len(session.failures))]})
        cost0 = editor.cost
        trace = run_editor(editor, session, max_turns=max_turns)
        sub = session.final
        write(f"{d}/editor-transcript.json", dict(trace, tool_calls=session.calls, tests_used=session.tested,
                                                  best_practice_patch=session.best))
        write(f"{d}/submission.json", sub if sub is not None else {"submitted": False, "reason": trace["stop_reason"]})
        print(f"[round {r}] editor stop: {trace['stop_reason']}; verifying", flush=True)
        report, selected = verify_round(incumbent, sub, r)
        report["editor_stop_reason"] = trace["stop_reason"]
        report["editor_cost_usd"] = round(editor.cost - cost0, 4)
        write(f"{d}/verifier-report.json", report)
        if report["accepted"]:
            dump_weights(selected, f"{d}/accepted-weights.json")
        history.append(history_entry(report, sub, trace["stop_reason"]))
        summary_rounds.append(history[-1])
        print(f"[round {r}] " + json.dumps(history[-1]), flush=True)
        incumbent = selected
        if publish:
            publish(f"Round {r}: {'accepted' if report['accepted'] else 'not promoted'}")
    print("[audit] final audit on unseen seeds", flush=True)
    audit = comparison(original, incumbent, AUDIT_SEEDS)
    audit.update(original_hash=fingerprint(original), selected_hash=fingerprint(incumbent),
                 note="Not used for promotion. Never shown to the editor.")
    write(f"{out_dir}/final-audit.json", audit)
    dump_weights(incumbent, f"{out_dir}/weights_llm_loop.json")
    summary = {"plan": plan, "rounds": summary_rounds, "accepted_rounds": sum(h["accepted"] for h in summary_rounds),
               "selected_hash": fingerprint(incumbent), "changed_vs_original": int(sum(
                   np.count_nonzero(incumbent[k] != original[k]) for k in KEYS)),
               "final_audit": {k: audit[k] for k in ("episodes", "gain", "paired_standard_error", "wins", "losses", "ties")},
               "audit_original": audit["baseline"], "audit_selected": audit["candidate"],
               "audit_greedy_original": audit["greedy_baseline"], "audit_greedy_selected": audit["greedy_candidate"],
               "editor_usage": dict(editor.usage), "editor_cost_usd": round(editor.cost, 4),
               "editor_providers": dict(editor.providers),
               "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write(f"{out_dir}/summary.json", summary)
    if publish:
        publish("Final audit and selected weights")
    print("[done] " + json.dumps({k: summary[k] for k in ("accepted_rounds", "changed_vs_original", "final_audit",
                                                           "editor_cost_usd")}), flush=True)
    return summary


def main():
    repo = os.environ.get("LOOP_REPO", "")
    out = os.environ.get("LOOP_OUT", "experiment")
    rounds = int(os.environ.get("LOOP_ROUNDS", "3"))
    mode = os.environ.get("LOOP_EDITOR", "hf")
    weights_path = os.environ.get("LOOP_WEIGHTS", "")
    expect = os.environ.get("LOOP_ORIGINAL_SHA256", "")
    token = os.environ.get("HF_TOKEN", "")
    publish = None
    if repo:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=token)
        if not weights_path and not os.environ.get("LOOP_WEIGHTS_URL"):
            weights_path = hf_hub_download(repo, "original/weights.json", token=token)

        def publish(message):
            api.upload_folder(repo_id=repo, folder_path=out, path_in_repo="experiment", commit_message=message)
    url = os.environ.get("LOOP_WEIGHTS_URL", "")
    if url:      # for example the file the live page itself loads
        import requests
        weights_path = "original-weights.json"
        open(weights_path, "wb").write(requests.get(url, timeout=120).content)
    raw = open(weights_path, "rb").read()
    print(f"[start] original weights sha256 {hashlib.sha256(raw).hexdigest()}", flush=True)
    if expect and hashlib.sha256(raw).hexdigest() != expect:
        raise SystemExit("Original weights file does not match the pinned sha256")
    original = load_weights(weights_path)
    if mode == "hf":
        models = [m for m in os.environ.get("LOOP_MODELS", "moonshotai/Kimi-K3").split(",") if m]
        editor = HFEditor(models, token, float(os.environ.get("LOOP_COST_CAP_USD", "8")))
        label = "LLM via Hugging Face Inference Providers: " + ", ".join(models)
    else:
        editor, label = ScriptedEditor(), "scripted stand-in (not an LLM)"
    run_loop(original, editor, out, rounds=rounds, max_turns=int(os.environ.get("LOOP_MAX_TURNS", "30")),
             max_tests=int(os.environ.get("LOOP_MAX_TESTS", "20")), publish=publish, editor_label=label)


if __name__ == "__main__":
    main()
