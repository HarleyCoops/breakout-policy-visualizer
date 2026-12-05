# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=2.1,<3", "huggingface_hub>=0.34"]
# ///
"""Draw results.png for a finished run.

  python gym/loop/make_figure.py EXPERIMENT_DIR OUT.png      # local records
  LOOP_REPO=owner/name uv run gym/loop/make_figure.py        # read the records from the Hub; upload the figure
                                                             # and top-level copies of the selected weights
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"


def draw(exp, out):
    plan = json.load(open(f"{exp}/plan.json"))
    audit = json.load(open(f"{exp}/final-audit.json"))
    rounds = [json.load(open(f"{exp}/round-{r:02d}/verifier-report.json")) for r in range(plan["rounds"])]
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [2.1, 1, 1]})

    # panel 1: one dot per round, gain with a +-2 SE interval; filled = promoted
    a.axhline(0, color=MUTED, lw=1)
    a.axhline(0.10, color=MUTED, lw=1, ls=(0, (4, 3)))
    a.annotate("gate:\ngain > 0.10", xy=(1.012, 0.10), xycoords=("axes fraction", "data"), va="center", ha="left",
               color=MUTED, fontsize=9.5)
    top = a.get_xaxis_transform()      # x in data units, y in axes fraction: one label band above all intervals
    lo_all, hi_all = [0.0], [0.2]
    for i, r in enumerate(rounds):
        if not r.get("valid"):
            a.text(i, 0.98, "no valid patch\nsubmitted", transform=top, ha="center", va="top", color=MUTED, fontsize=9.5)
            continue
        g, se = r["gate"]["gain"], r["gate"]["paired_standard_error"]
        lo, hi = g - 2 * se, g + 2 * se
        lo_all.append(lo); hi_all.append(hi)
        a.plot([i, i], [lo, hi], color=BLUE, lw=2, solid_capstyle="round")
        a.plot([i], [g], "o", ms=11, mfc=BLUE if r["accepted"] else "white", mec=BLUE, mew=2, zorder=3)
        a.text(i + 0.09, g, f"{g:+.2f}", va="center", ha="left", fontsize=11,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        a.text(i, 0.98, ("PROMOTED" if r["accepted"] else "not promoted") + f"\n{r['changed_parameters']} numbers changed",
               transform=top, ha="center", va="top", fontsize=9.5, color=INK if r["accepted"] else MUTED)
    span = max(hi_all) - min(lo_all)
    a.set_ylim(min(lo_all) - 0.12 * span, max(hi_all) + 0.28 * span)
    a.set_xlim(-0.5, len(rounds) - 0.5)
    a.set_xticks(range(len(rounds)), [f"round {i}" for i in range(len(rounds))])
    a.set_ylabel("change in bricks per game (candidate - incumbent)")
    a.set_title("Promotion gate: 512 fresh matched games per round\n(dot = mean gain, bar = ±2 standard errors, filled = promoted)", fontsize=11.5)
    a.yaxis.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)

    def bars(ax, vals, title, ylabel, fmt, ymax):
        xs = [0, 1]
        ax.bar(xs, vals, width=0.56, color=[BLUE, ORANGE], edgecolor="white", linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=12)
        ax.set_xticks(xs, ["original\nPPO weights", "after\nthe loop"])
        ax.set_ylim(0, ymax); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11.5)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)

    mb = [audit["baseline"]["mean_bricks"], audit["candidate"]["mean_bricks"]]
    p20 = [audit["baseline"]["pct_past_step_20"], audit["candidate"]["pct_past_step_20"]]
    bars(b, mb, f"Final audit: {audit['episodes']:,} unseen games\nmean bricks per game (24 clears the board)",
         "bricks per game", "{:.2f}", max(6.0, max(mb) * 1.3))
    bars(c, p20, "Final audit: games that get\npast step 20", "% of sampled games", "{:.1f}%", 100)
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=3)
    fig.savefig(out, dpi=110, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    repo = os.environ.get("LOOP_REPO", "")
    if repo:
        from huggingface_hub import HfApi, snapshot_download
        import hashlib, shutil
        import numpy as np
        root = snapshot_download(repo, allow_patterns=["experiment/*.json", "experiment/round-*/verifier-report.json"],
                                 token=os.environ.get("HF_TOKEN"))
        exp = os.path.join(root, "experiment")
        os.makedirs("final", exist_ok=True)
        draw(exp, "final/results.png")
        shutil.copyfile(os.path.join(exp, "weights_llm_loop.json"), "final/weights.json")
        w = json.load(open("final/weights.json"))
        np.savez("final/policy_weights.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in w.items()})
        for f in ("weights.json", "policy_weights.npz"):
            print(f, "sha256", hashlib.sha256(open(f"final/{f}", "rb").read()).hexdigest())
        HfApi(token=os.environ.get("HF_TOKEN")).upload_folder(
            repo_id=repo, folder_path="final", commit_message="Add results figure and top-level copies of the selected weights")
    else:
        draw(sys.argv[1], sys.argv[2])
