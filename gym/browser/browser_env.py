"""Exact Python port of the browser physics in src/main.js (stepEnv / observation / resetEnv).

Differences from gym/assets/game.py (the physics the earlier repairs were scored on):
  * paddle is 2 cells wide, stored as its LEFT cell (1..7); game.py uses a 3-wide paddle centred 2..7
  * the paddle always starts at col 4; the ball starts at col 2..6
  * a miss happens when the ball reaches row 9; the paddle bounce puts the ball back on row 7
  * brick hits only check the destination cell, and there is no step limit
"""
import numpy as np

PADDLE_ROW, PADDLE_W = 8, 2
BRICKS0 = frozenset(r * 10 + c for r in (1, 2, 3) for c in range(1, 9))


class Env:
    __slots__ = ("paddle", "r", "c", "vr", "vc", "bricks", "prev", "over", "score", "step_n", "result")

    def __init__(self, ball_c=4, vc=1, paddle=4, r=6, vr=-1, bricks=BRICKS0):
        self.paddle, self.r, self.c, self.vr, self.vc = paddle, r, ball_c, vr, vc
        self.bricks = set(bricks)
        self.prev = []
        self.over, self.score, self.step_n, self.result = False, 0, 0, None

    @classmethod
    def browser_reset(cls, rng):
        # resetEnv(): c = 2 + floor(rand*5); vc = rand < .5 ? -1 : 1
        c = 2 + int(rng.integers(0, 5))
        vc = -1 if rng.random() < 0.5 else 1
        return cls(ball_c=c, vc=vc)

    def copy(self):
        e = Env.__new__(Env)
        e.paddle, e.r, e.c, e.vr, e.vc = self.paddle, self.r, self.c, self.vr, self.vc
        e.bricks, e.prev = set(self.bricks), list(self.prev)
        e.over, e.score, e.step_n, e.result = self.over, self.score, self.step_n, self.result
        return e

    def obs(self):
        x = np.zeros(500, dtype=np.float64)
        for i in range(10):
            for (r, c) in ((0, i), (9, i), (i, 0), (i, 9)):
                x[(r * 10 + c) * 5 + 3] = 1
        for k in range(PADDLE_W):
            x[(PADDLE_ROW * 10 + self.paddle + k) * 5 + 0] = 1
        x[(self.r * 10 + self.c) * 5 + 1] = 1
        for b in self.bricks:
            x[b * 5 + 2] = 1
        for (r, c) in self.prev:
            x[(r * 10 + c) * 5 + 4] = 1
        return x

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
            vc = -vc; nc = c + vc
        if nr <= 0:
            vr = -vr; nr = r + vr
        if nr * 10 + nc in self.bricks:
            self.bricks.discard(nr * 10 + nc)
            self.score += 1
            vr = -vr; nr = r + vr
            ev = "brick"
        if nr == PADDLE_ROW and self.paddle <= nc < self.paddle + PADDLE_W:
            vr = -abs(vr); nr = PADDLE_ROW - 1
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


def catch_schedule(env, horizon=400):
    """The ball's path never depends on the paddle except at a catch, and a catch always
    bounces the same way. So simulate with an always-catching paddle and record, for each
    future step t (1-based), the column the paddle must cover, or None.
    Returns (needs, end) where end is the step at which the game clears (or horizon)."""
    e = env.copy()
    needs = []
    while len(needs) < horizon and not e.over:
        r, c, vr, vc = e.r, e.c, e.vr, e.vc
        nr, nc = r + vr, c + vc
        if nc <= 0 or nc >= 9:
            vc = -vc; nc = c + vc
        if nr <= 0:
            vr = -vr; nr = r + vr
        if nr * 10 + nc in e.bricks:
            vr = -vr; nr = r + vr
        need = nc if nr == PADDLE_ROW else None
        # Fake a catch: put the paddle under the ball for this step only, without moving it otherwise.
        saved = e.paddle
        if need is not None:
            e.paddle = min(nc, 7)
        e.step(0)
        e.paddle = saved
        needs.append(need)
    return needs, len(needs)


def survival_table(env, horizon=400):
    """V[t][p] = max steps survivable from time t with paddle left-cell p (before the move at t).
    Exact DP; returns (V, needs)."""
    needs, T = catch_schedule(env, horizon)
    V = np.zeros((T + 1, 9), dtype=np.int32)
    V[T, :] = 0
    for t in range(T - 1, -1, -1):
        for p in range(1, 8):
            best = 0
            for q in (p, max(1, p - 1), min(7, p + 1)):
                n = needs[t]
                if n is not None and not (q <= n < q + PADDLE_W):
                    val = 1  # this step happens, then game over
                else:
                    val = 1 + V[t + 1, q]
                best = max(best, val)
            V[t, p] = best
    return V, needs


def safe_actions(env, horizon=400):
    """Set of actions (0..4) achieving maximal survival from this state, and that max."""
    V, needs = survival_table(env, horizon)
    p = env.paddle
    vals = {}
    for a in range(5):
        q = max(1, p - 1) if a == 3 else (min(7, p + 1) if a == 4 else p)
        n = needs[0] if needs else None
        if n is not None and not (q <= n < q + PADDLE_W):
            vals[a] = 1
        else:
            vals[a] = 1 + (V[1, q] if len(needs) > 0 else 0)
    m = max(vals.values())
    return [a for a in range(5) if vals[a] == m], m, len(needs)
