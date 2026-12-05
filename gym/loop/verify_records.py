"""Independent re-check of a published run. Rebuilds every candidate from the recorded
scalar edits, replays every gate and the final audit, and compares all numbers and hashes.

  python gym/loop/verify_records.py EXPERIMENT_DIR [ORIGINAL_WEIGHTS_JSON]
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trained_loop as T


def close(a, b):
    return abs(a - b) < 1e-9


def main(exp, weights):
    original = T.load_weights(weights)
    plan = json.load(open(f"{exp}/plan.json"))
    ok = [("original hash", T.fingerprint(original) == plan["original_hash"])]
    cur = original
    for r in range(plan["rounds"]):
        d = f"{exp}/round-{r:02d}"
        rep = json.load(open(f"{d}/verifier-report.json"))
        ok.append((f"round {r} incumbent hash", rep["incumbent_hash"] == T.fingerprint(cur)))
        ok.append((f"round {r} incumbent file", T.fingerprint(T.load_weights(f"{d}/incumbent-weights.json")) == T.fingerprint(cur)))
        if rep.get("valid"):
            sub = json.load(open(f"{d}/submission.json"))
            cand, resolved, changed = T.apply_edits(cur, sub["edits"])
            again, _, _ = T.apply_edits(cur, [{"tensor": e["tensor"], "index": e["index"], "value": e["value"]}
                                              for e in rep["resolved_edits"]])
            ok.append((f"round {r} candidate hash (from submission)", T.fingerprint(cand) == rep["candidate_hash"]))
            ok.append((f"round {r} candidate hash (from resolved edits)", T.fingerprint(again) == rep["candidate_hash"]))
            ok.append((f"round {r} changed parameters", changed == rep["changed_parameters"]))
            g = T.comparison(cur, cand, T.promotion_seeds(r))
            ok.append((f"round {r} gate gain", close(g["gain"], rep["gate"]["gain"])))
            ok.append((f"round {r} gate SE", close(g["paired_standard_error"], rep["gate"]["paired_standard_error"])))
            ok.append((f"round {r} gate per-game bricks", g["candidate_bricks"] == rep["gate"]["candidate_bricks"]
                       and g["baseline_bricks"] == rep["gate"]["baseline_bricks"]))
            ok.append((f"round {r} decision", T.passes_gate(g, changed) == rep["accepted"]))
            if rep["accepted"]:
                cur = cand
        else:
            ok.append((f"round {r} not promoted without a valid patch", not rep["accepted"]))
        ok.append((f"round {r} selected hash", rep["selected_hash"] == T.fingerprint(cur)))
    summary = json.load(open(f"{exp}/summary.json"))
    audit = json.load(open(f"{exp}/final-audit.json"))
    ok.append(("selected weights file", T.fingerprint(T.load_weights(f"{exp}/weights_llm_loop.json")) == T.fingerprint(cur)))
    ok.append(("summary selected hash", summary["selected_hash"] == T.fingerprint(cur)))
    a = T.comparison(original, cur, T.AUDIT_SEEDS)
    ok.append(("audit gain", close(a["gain"], audit["gain"])))
    ok.append(("audit SE", close(a["paired_standard_error"], audit["paired_standard_error"])))
    ok.append(("audit per-game bricks", a["candidate_bricks"] == audit["candidate_bricks"]))
    ok.append(("audit greedy", a["greedy_candidate"]["bricks_per_start"] == audit["greedy_candidate"]["bricks_per_start"]))
    for name, good in ok:
        print(("PASS " if good else "FAIL ") + name)
    print(f"{sum(g for _, g in ok)} of {len(ok)} checks passed")
    return all(g for _, g in ok)


if __name__ == "__main__":
    exp = sys.argv[1]
    w = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "weights.json")
    sys.exit(0 if main(exp, w) else 1)
