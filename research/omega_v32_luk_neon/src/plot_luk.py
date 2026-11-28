"""Pareto figure: mean life NLL vs Core CPU and vs unique exposure, replication cohort (105301-105316)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
R = json.load(open("reports/life_E002_replication.json"))["table"]
CORE = {"LateRank", "ProbeChoose", "LearnUse", "NoComposition"}
fams = [("SFK_delay_dev", "delay"), ("SFK_integrator_dev", "integrator"), ("RSL_hybrid_dev", "hybrid")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555"})
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for col, (f, name) in enumerate(fams):
    t = R[f]
    for row, (key, lab, scale) in enumerate((("cpu", "Core CPU per life (s, NumPy, log scale)", "log"), ("exposure", "Unique new transitions per life", "linear"))):
        ax = axes[row, col]
        for a, v in t.items():
            core = a in CORE
            ax.scatter(v[key], v["nll"], s=46, marker="o" if core else "s", color="#257de0" if core else "#f47230",
                       edgecolor="white", linewidth=2, zorder=3)
            if not core:
                ax.annotate(a, (v[key], v["nll"]), textcoords="offset points", xytext=((6, 7) if name == "hybrid" else (6, -11)) if (a == "MonoReplay" and key == "exposure") else ((6, -11) if (a == "Window32" and key == "exposure" and name == "hybrid") else (6, 4)), fontsize=7.5, color="#333333")
        cx = [v[key] for a, v in t.items() if a in CORE]; cy = [v["nll"] for a, v in t.items() if a in CORE]
        ax.annotate("Core arms (LateRank, ProbeChoose,\nLearnUse, NoComposition overlap)", (cx[0], cy[0]), xycoords="data",
                    xytext=(0.30, 0.72), textcoords="axes fraction", fontsize=7.5, color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))
        ax.set_xscale(scale)
        if scale == "log":
            from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter
            ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4])); ax.xaxis.set_major_formatter(FormatStrFormatter("%g")); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_xlabel(lab)
        if scale == "linear":
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f"{x/1000:.0f}k"))
        if col == 0: ax.set_ylabel("Mean heldout NLL (nats, lower better)")
        if row == 0: ax.set_title(f"{name} · 16 replication roots", fontsize=10, color="#111111", loc="left")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker="o", ls="", color="#257de0", ms=7), Line2D([], [], marker="s", ls="", color="#f47230", ms=7)],
           ["Core lifecycle arms (knowledge creation)", "Non-modular baselines"], loc="upper right", frameon=False, ncol=2)
fig.suptitle("v3.2 LUK replication: no Core arm reaches the Pareto front of strong baselines", x=0.01, ha="left", fontsize=11, color="#111111")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("reports/LUK_PARETO_REPLICATION.png", dpi=150)
