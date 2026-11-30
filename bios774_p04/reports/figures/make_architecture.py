"""Draws reports/figures/architecture.png (the agent architecture figure in report.md)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 110); ax.set_ylim(0, 52); ax.axis("off")
C = {"in": "#E8EEF7", "agent": "#FFF4E0", "step": "#FFFFFF", "tool": "#E9F5EC", "out": "#F3E9F7", "edge": "#555555"}


def box(x, y, w, h, text, fc, fs=8.5, bold=False, ec=C["edge"], lw=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else None,
            wrap=True)


def arrow(x1, y1, x2, y2, style="-|>", ls="-", color=C["edge"], rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, color=color, lw=1.1,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


# inputs
box(1, 38, 17, 10, "Dataset\n(dataset.json, obs.csv,\ncounts / image / text)", C["in"])
box(1, 24, 17, 10, "User objective\n(plain language)", C["in"])
box(1, 9, 17, 10, "run_agent.sh\n(one command)", C["in"], bold=True)
arrow(9.5, 38, 9.5, 34); arrow(9.5, 24, 9.5, 19)

# agent frame
ax.add_patch(FancyBboxPatch((22, 13), 66, 37, boxstyle="round,pad=0.4,rounding_size=1.5", fc=C["agent"], ec="#C08A2B",
                            lw=1.4))
ax.text(55, 48, "Decision layer — Claude (Claude Code, headless) reads AGENTS.md + 7 skills", ha="center",
        fontsize=9.5, weight="bold")
arrow(18, 14, 22.5, 20)
steps = [("1 Inspect\nprofile", "AGENTS.md"), ("2 Objective\nquestions, use-time\nconstraint, criteria", "objective"),
         ("3 Challenges\nkeep / note /\ndismiss", "challenges"), ("4 Analysis plan\nquestion → analysis\n→ baseline → criterion", "planning")]
xs = [24, 39.5, 55, 70.5]
for (t, s), x in zip(steps, xs):
    box(x, 33, 14, 11, t, C["step"], fs=7.6)
    ax.text(x + 7, 31.4, s if s == "AGENTS.md" else f"skill: {s}", ha="center", fontsize=6.3, color="#8a5a00", style="italic")
for x in xs[:-1]:
    arrow(x + 14.4, 38.5, x + 15.1, 38.5)
steps2 = [("5 Execute\none analysis\nat a time", "planning"), ("6 Evaluate\nvs baseline, chance,\nplanned criterion", "evaluation"),
          ("8 Recommend\n+ report", "reporting")]
xs2 = [70.5, 55, 24]
for (t, s), x in zip(steps2, xs2):
    box(x, 16, 14, 11, t, C["step"], fs=7.6)
    ax.text(x + 7, 14.4, f"skill: {s}", ha="center", fontsize=6.3, color="#8a5a00", style="italic")
box(39.5, 16, 14, 11, "7 Revise plan\n(≤ 3; binding\ntriggers)", "#FDE2E2", fs=7.6)
ax.text(46.5, 28.2, "appended to plan", ha="center", fontsize=6.3, color="#8a5a00", style="italic")
arrow(77.5, 33, 77.5, 27.6)            # plan -> execute
arrow(70.1, 21.5, 69.4, 21.5)          # execute -> evaluate
arrow(54.6, 21.5, 53.9, 21.5)          # evaluate -> revise
arrow(46.5, 27.4, 74, 27.4, rad=-0.35, ls="--")  # revise -> execute (loop)
arrow(62, 15.8, 31, 15.8, rad=-0.12)      # evaluate -> recommend, routed below the boxes
ax.text(46.5, 13.2, "", fontsize=6.3)
ax.text(46.5, 11.0, "all criteria checked → recommend", fontsize=6.5, ha="center", color="#555")

# tools
box(91, 27, 18, 23,
    "Compute layer: tools/\n(dataset-agnostic, no decisions)\n\ninspect_data · preprocess\n"
    "diagnose (challenges)\ncluster · differential\nconcordance · classify\ntrain · evaluate · compare_runs\n"
    "log_decision · run_summary\nexport_report", C["tool"], fs=7)
arrow(88.4, 22, 91, 30, style="<|-|>")
ax.text(89.8, 20.5, "calls / reads\nJSON + PNG", fontsize=6.3, ha="center")

# outputs
box(91, 1, 18, 21,
    "outputs/<run_id>/\nprofile · challenges\nanalysis_plan.md\ndecisions.jsonl\nmetrics JSON + figures\n\n"
    "reports/generated_report_N\n(.md + .pdf)", C["out"], fs=7)
box(24, 1, 64, 7,
    "Hard rules: evidence or it didn't happen · plan before analysing · fit on train, choose on val, report on test\n"
    "always a baseline (paired CI) · criteria reported as written · nothing used in practice tuned on test · never edit tools/",
    "#F4F4F4", fs=7)
fig.tight_layout()
fig.savefig("architecture.png", dpi=200)
