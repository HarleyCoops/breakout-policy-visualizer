"""Compare the loop's Python physics with the real src/main.js code, step by step, in Node.
Run from anywhere: python gym/loop/check_port.py"""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from trained_loop import Env

rng = np.random.default_rng(1)
script = [{"c": int(rng.integers(2, 7)), "vc": int(rng.choice([-1, 1])),
           "actions": [int(a) for a in rng.integers(0, 5, 300)]} for _ in range(400)]
js = json.loads(subprocess.run(["node", os.path.join(HERE, "..", "browser", "jsref.js")],
                               input=json.dumps(script), capture_output=True, text=True).stdout)
bad = steps = 0
for ep, tr in zip(script, js):
    e = Env(ball_c=ep["c"], vc=ep["vc"])
    for act, ref in zip(ep["actions"], tr):
        s = "".join(f"{i}," for i in np.nonzero(e.obs())[0])
        ev = e.step(act); steps += 1
        ref[1] = "brick" if ref[1] and ref[1].startswith("brick") else ("bounce" if ref[1] == "paddle bounce" else ref[1])
        if [s, ev, e.paddle, e.r, e.c, e.score] != ref:
            bad += 1; break
print("episodes", len(js), "steps compared", steps, "mismatching episodes", bad)
sys.exit(1 if bad else 0)
