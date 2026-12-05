"""Tests for the trained-weights repair loop. Run: python -m pytest -q test_trained_loop.py"""
import json
import os

import numpy as np
import pytest

import trained_loop as T

WEIGHTS = os.environ.get("LOOP_WEIGHTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "weights.json"))


@pytest.fixture(scope="module")
def w():
    return T.load_weights(WEIGHTS)


@pytest.fixture(scope="module")
def session(w):
    return T.Session(w, 0, [], max_tests=6)


def test_shapes_and_parameter_count(w):
    assert sum(v.size for v in w.values()) == 17253


def test_seed_sets_do_not_overlap():
    sets = [set(T.mine_seeds(r)) for r in range(3)] + [set(T.practice_seeds(r)) for r in range(3)] + \
           [set(T.promotion_seeds(r)) for r in range(3)] + [set(T.AUDIT_SEEDS)]
    assert sum(len(s) for s in sets) == len(set().union(*sets))


def test_play_is_deterministic_and_paired(w):
    n = T.Net(w)
    assert T.play(n, seed=7) == T.play(n, seed=7)
    c = T.comparison(w, w, range(100, 164))
    assert c["gain"] == 0 and c["ties"] == 64 and not T.passes_gate(c, 1)


def test_oracle_agrees_with_simulation():
    # Following a best action must never survive fewer steps than the oracle promises.
    for start in T.STARTS:
        e = T.Env(ball_c=start[0], vc=start[1])
        promised = max(T.action_values(e, 80))
        steps = 0
        while not e.over and steps < 80:
            vals = T.action_values(e, 80 - steps)
            e.step(int(np.argmax(vals)))
            steps += 1
        assert steps >= min(promised, 80)


def test_oracle_marks_a_losing_action():
    e = T.Env(ball_c=4, vc=1, paddle=4, r=6, vr=1)   # ball lands on column 6 at the second step
    vals = T.action_values(e, 50)
    assert vals[4] > vals[3] and vals[0] == vals[1] == vals[2]


@pytest.mark.parametrize("bad", [
    [],
    [{"tensor": "W9", "index": [0, 0], "value": 1}],
    [{"tensor": "W3", "index": [32, 0], "value": 1}],
    [{"tensor": "W3", "index": [0], "value": 1}],
    [{"tensor": "W3", "index": [0, 0], "value": 1, "delta": 1}],
    [{"tensor": "W3", "index": [0, 0]}],
    [{"tensor": "W3", "index": [0, 0], "value": "1"}],
    [{"tensor": "W3", "index": [0, 0], "value": float("nan")}],
    [{"tensor": "W3", "index": [0, 0], "value": 500}],
    [{"tensor": "W3", "index": [0, 0], "value": 1}, {"tensor": "W3", "index": [0, 0], "delta": 1}],
    [{"tensor": "W3", "index": [0, 0], "value": 1, "code": "import os"}],
    [{"tensor": "b3", "index": [i % 5], "delta": 0.1} for i in range(65)],
    "W3[0,0]=1",
])
def test_invalid_edits_are_rejected(w, bad):
    with pytest.raises(ValueError):
        T.apply_edits(w, bad)


def test_edits_apply_value_and_delta_without_touching_the_base(w):
    before = T.fingerprint(w)
    cand, resolved, changed = T.apply_edits(w, [{"tensor": "b3", "index": [3], "delta": 0.5},
                                                {"tensor": "W3", "index": [1, 2], "value": 0.25}])
    assert changed == 2 and T.fingerprint(w) == before and T.fingerprint(cand) != before
    assert cand["b3"][3] == pytest.approx(w["b3"][3] + 0.5) and cand["W3"][1, 2] == 0.25
    assert resolved[0]["old"] == pytest.approx(float(w["b3"][3]))


def test_gate_rule():
    g = {"gain": 0.5, "paired_standard_error": 0.1,
         "greedy_candidate": {"mean_bricks": 3.0}, "greedy_baseline": {"mean_bricks": 3.0}}
    assert T.passes_gate(g, 2)
    assert not T.passes_gate(g, 0)                                           # no real change
    assert not T.passes_gate(dict(g, gain=0.09), 2)                          # gain too small
    assert not T.passes_gate(dict(g, paired_standard_error=0.3), 2)          # not clear of noise
    assert not T.passes_gate(dict(g, greedy_candidate={"mean_bricks": 2.9}), 2)  # greedy regression


def test_mined_failures_are_real(w, session):
    assert session.failures
    for f in session.failures:
        assert f["decisive"] and 0 < f["unsafe_mass"] <= 1
        assert max(f["vals"]) > min(f["vals"])


def test_draft_moves_the_gap_to_the_margin(w, session):
    d = session.draft_readout_edit(0, margin=1.5, protect=50.0, max_assignments=64)
    composed, _ = session._compose(drafts=[{"draft_id": d["draft_id"]}])
    cand, _, changed = T.apply_edits(w, composed)
    assert changed == d["assignments"] <= 64
    f = session.failures[0]
    z = T.Net(cand).logits(f["env"])
    assert z[d["safe_action"]] - z[d["wrong_action"]] == pytest.approx(1.5, abs=1e-6)


def test_compose_scales_and_merges(w, session):
    a = session.draft_readout_edit(0, max_assignments=8)["draft_id"]
    composed, parts = session._compose(edits=[{"tensor": "b3", "index": [0], "delta": -0.1}],
                                       drafts=[{"draft_id": a, "scale": 0.5}, {"draft_id": a, "scale": 0.5}])
    full, _ = session._compose(drafts=[{"draft_id": a}])
    key = lambda e: (e["tensor"], tuple(e["index"]))
    assert {key(e): round(e["delta"], 12) for e in composed if e["tensor"] == "W3"} == \
           {key(e): round(e["delta"], 12) for e in full}
    assert parts["own_edits"] == 1 and len(parts["drafts_used"]) == 2
    with pytest.raises(ValueError):
        session._compose()
    with pytest.raises(ValueError):
        session._compose(drafts=[{"draft_id": 999}])


def test_tool_errors_do_not_crash_or_spend_tests(session):
    left = session.tests_left
    assert "error" in session.dispatch("no_such_tool", {})
    assert "error" in session.dispatch("inspect_failure", {"failure_id": 99})
    assert "error" in session.dispatch("inspect_failure", None)
    assert "error" in session.dispatch("read_weights", {"tensor": "W1"})
    out = session.dispatch("test_patch", {"edits": [{"tensor": "W3", "index": [99, 0], "value": 1}]})
    assert out["valid"] is False and session.tests_left == left


def test_editor_never_sees_promotion_or_audit_seeds(session):
    blob = json.dumps([session.get_overview(), session.inspect_failure(0),
                       session.test_patch(edits=[{"tensor": "b3", "index": [0], "delta": 0.01}])])
    assert set(session.seeds) == set(T.practice_seeds(0))
    for forbidden in ("60000", "90000", "promotion_seed", "audit_seed"):
        assert forbidden not in blob


def test_practice_budget_is_enforced(w):
    s = T.Session(w, 0, [], max_tests=1)
    assert s.test_patch(edits=[{"tensor": "b3", "index": [0], "delta": 0.01}])["valid"]
    out = s.test_patch(edits=[{"tensor": "b3", "index": [0], "delta": 0.02}])
    assert out["valid"] is False and "No practice tests left" in out["error"]


def test_no_submission_keeps_the_incumbent(w):
    report, selected = T.verify_round(w, None, 0)
    assert not report["accepted"] and T.fingerprint(selected) == T.fingerprint(w)


def test_harmful_patch_is_rejected(w):
    sub = {"edits": [{"tensor": "b3", "index": [3], "value": 50.0}]}     # always push left
    report, selected = T.verify_round(w, sub, 0)
    assert report["valid"] and not report["accepted"] and report["gate"]["gain"] < 0
    assert T.fingerprint(selected) == T.fingerprint(w)


def test_invalid_submission_is_recorded_not_raised(w):
    report, selected = T.verify_round(w, {"edits": [{"tensor": "W3", "index": [0, 9], "value": 1}]}, 0)
    assert not report["valid"] and "error" in report and T.fingerprint(selected) == T.fingerprint(w)


def test_full_loop_with_scripted_editor(w, tmp_path):
    out = str(tmp_path / "exp")
    summary = T.run_loop(w, T.ScriptedEditor(), out, rounds=2, editor_label="scripted stand-in (not an LLM)")
    assert os.path.exists(f"{out}/plan.json") and os.path.exists(f"{out}/final-audit.json")
    selected = T.load_weights(f"{out}/weights_llm_loop.json")
    assert T.fingerprint(selected) == summary["selected_hash"]
    # Replaying the recorded accepted patches on the original weights reproduces the selected policy.
    cur = w
    for r in range(2):
        rep = json.load(open(f"{out}/round-{r:02d}/verifier-report.json"))
        assert rep["incumbent_hash"] == T.fingerprint(cur)
        if rep["accepted"]:
            cur, _, _ = T.apply_edits(cur, [{"tensor": e["tensor"], "index": e["index"], "value": e["value"]}
                                            for e in rep["resolved_edits"]])
            assert T.fingerprint(cur) == rep["candidate_hash"]
    assert T.fingerprint(cur) == summary["selected_hash"]


class _SilentEditor:
    cost, usage, providers = 0.0, {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}, {}

    def chat(self, messages, tools):
        return {"role": "assistant", "content": "I think the weights are fine."}, {"model": "x", "provider": "x", "usage": {}}


def test_editor_that_never_uses_tools_changes_nothing(w, tmp_path):
    summary = T.run_loop(w, _SilentEditor(), str(tmp_path / "e"), rounds=1, editor_label="silent")
    assert summary["accepted_rounds"] == 0 and summary["changed_vs_original"] == 0
    assert summary["rounds"][0]["editor_stop_reason"] == "no_tool_calls"


class _BrokenArgsEditor(_SilentEditor):
    def __init__(self):
        self.n = 0

    def chat(self, messages, tools):
        self.n += 1
        args = "{not json" if self.n == 1 else json.dumps({"diagnosis": "bias", "edits": [{"tensor": "b3", "index": [0], "delta": -0.2}]})
        name = "test_patch" if self.n == 1 else "submit_patch"
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{self.n}", "type": "function", "function": {"name": name, "arguments": args}}]}, \
            {"model": "x", "provider": "x", "usage": {}}


def test_malformed_tool_arguments_are_survivable(w, tmp_path):
    summary = T.run_loop(w, _BrokenArgsEditor(), str(tmp_path / "e"), rounds=1, editor_label="broken-args")
    r = summary["rounds"][0]
    assert r["editor_stop_reason"] == "submitted" and r["submitted"] and r["own_edits"] == 1
