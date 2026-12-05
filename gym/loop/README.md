# LLM repair loop for the trained policy

A bounded loop that lets a hosted language model edit the trained GridPolicyMLP weights for the
game this page plays (`src/main.js`). A simulation gate decides what is kept.

| File | Job |
|---|---|
| `trained_loop.py` | The whole loop in one file: physics, oracle, editor tools, verifier, controller |
| `test_trained_loop.py` | 32 tests: edit parser, gate, seed separation, tool errors, full loop with a scripted stand-in |
| `check_port.py` | Compares the Python physics with the real `main.js` in Node |
| `verify_records.py` | Replays every gate and the final audit from published records |
| `make_figure.py` | Draws `results.png` for a finished run |

## Protocol

The plan is written to `plan.json` and published before the first edit.

- **Rounds:** 3. Each round starts from the last promoted weights.
- **Editor budget per round:** 30 model turns, 20 practice tests, 64 scalar edits per patch.
- **Practice:** 128 games. The first practice patch with gain above 0.10, gain more than 2 standard
  errors above zero and no drop in deterministic play is submitted automatically. If the editor ends a
  round without a submission, nothing is submitted.
- **Promotion gate:** 512 fresh games with matched random numbers. Same rule as practice.
- **Final audit:** 1,024 games. Not used for promotion. Never shown to the editor.
- **Seeds:** mining 20000+, practice 40000+, promotion 60000+, audit 90000–91023. The sets do not overlap.
- **Score:** bricks broken per game in sampled (softmax) play, with a stop at 600 steps.

The editor has six tools: `get_overview`, `inspect_failure`, `read_weights`, `draft_readout_edit`,
`test_patch` and `submit_patch`. `draft_readout_edit` is a calculator: it returns a closed-form edit to
the readout layer for one failure state. The editor decides which failures to target, how large the
edit is, and how to combine drafts with its own edits. Each submission records which part came from
the calculator and which part the editor wrote.

## Run it

```bash
# offline, with the scripted stand-in (not an LLM)
LOOP_EDITOR=scripted LOOP_OUT=dry LOOP_WEIGHTS=weights.json python3 gym/loop/trained_loop.py

# hosted, as a Hugging Face Job (needs a token with inference and write scopes)
hf jobs uv run --secrets HF_TOKEN --timeout 3h \
  -e LOOP_MODELS=moonshotai/Kimi-K3:fireworks-ai -e LOOP_REPO=<owner>/<model-repo> \
  -e LOOP_WEIGHTS_URL=https://harleycoops.github.io/breakout-policy-visualizer/weights.json \
  -e LOOP_COST_CAP_USD=8 gym/loop/trained_loop.py
```

## Run 01 (5 December 2026)

Editor: `moonshotai/Kimi-K3` through Hugging Face Inference Providers (Fireworks). 51 model calls,
$1.64. Records: [HarleyCooper/grid-policy-mlp-browser-llm-loop-01](https://huggingface.co/HarleyCooper/grid-policy-mlp-browser-llm-loop-01).

| Round | Submission | Numbers changed | Gate gain (bricks) | Standard error | Decision |
|---|---|---:|---:|---:|---|
| 0 | 2 calculator drafts, combined by the editor | 16 | +0.559 | 0.114 | Promoted |
| 1 | The editor's own W3 edits | 4 | −0.162 | 0.089 | Rejected |
| 2 | The editor's own b3 edits | 2 | +0.068 | 0.052 | Rejected |

Final audit, original against selected: 2.96 → 3.62 bricks per game (gain 0.658, standard error 0.080);
past step 20 in 46.9% → 61.0% of games; board cleared in 0% → 0%.

For comparison, the scripted stand-in (calculator drafts only, no language model) gives 2.96 → 3.34 on
the same audit seeds. One run of each does not show that the language model is the better editor.
