import numpy as np, pandas as pd, matplotlib.pyplot as plt, json
from pathlib import Path
from matplotlib.lines import Line2D

O = Path("motivation_experiments")
R = O / "results"
F = O / "figures"
read = lambda k: pd.read_csv(R / (k + ".csv"), na_values="Missing")
ink = "#192f45"
red = "#c4393a"
gold = "#eba918"
amber = "#a56a04"
grey = "#536676"
teal = "#15766d"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aab7bf",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": grey,
        "ytick.color": grey,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
    }
)


def export(f, k):
    f.savefig(F / (k + ".pdf"), bbox_inches="tight", pad_inches=0.13)
    if k.startswith("Figure"):
        f.savefig(F / (k + ".png"), dpi=240, bbox_inches="tight", pad_inches=0.13)
        f.savefig(F / (k + ".svg"), bbox_inches="tight", pad_inches=0.13)
    plt.close(f)


d = read("residual_decomposition").query("group=='all' and seed=='mean'")
b = read("conflict_severity_vs_error").query("scheme=='fixed'")
a = read("association")
gt = read("gate_stability")


def severity(ax, t, sp, main=False):
    data = b[(b.task == t) & (b.split == sp)]
    ax.grid(axis="y", color="#dee5eb")
    ax.set_axisbelow(True)
    for i, (method, c, mark, label) in enumerate(
        [
            ("raw", red, "o", "Raw KD"),
            ("full", gold, "D", "Full SAIP"),
            ("gated", "#ffdf3a", "s", "Gated SAIP"),
        ]
    ):
        if i == 2 and (main or gt[gt.task == t].gate.iloc[0] == 1):
            continue
        h = data[data.method == method]
        y = h.brier
        ax.errorbar(
            h.bin + (i - 0.5) * 0.115,
            y,
            [y - h.brier_lo, h.brier_hi - y],
            color=c,
            mec=amber if i else red,
            marker=mark,
            capsize=3,
            ms=6,
            lw=1.7,
            elinewidth=1.1,
            label=label,
        )
    ax.set_xticks(
        range(6),
        [f"{l}\n({n})" for l, n in zip(["0", ".05", ".10", ".20", ".40", "1"], h.n)],
        fontsize=10,
    )
    ax.set_xlabel("Conflict magnitude · bin upper bound (n)", labelpad=7)
    ax.set_ylabel("Student Brier score")
    ax.margins(x=0.085, y=0.13)


def dots(ax):
    sub = d.query("task=='512/512' and split=='dev'").set_index("method")
    ax.set(xlim=(0.094, 0.237), ylim=(-0.57, 2.58))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axhspan(-0.43, 0.43, color="#fcedea")
    for j, (k, title) in enumerate(
        [
            ("target", "Target risk"),
            ("imitation", "Imitation error"),
            ("student", "Student risk"),
        ]
    ):
        y = 2 - j
        v, w = sub.loc[["raw", "full"], k]
        c = red if j == 2 else teal
        ax.text(0.097, y + 0.275, title, weight="bold", va="center", fontsize=12)
        ax.text(
            0.234,
            y + 0.275,
            f"{w-v:+.5f}",
            ha="right",
            color=c,
            weight="bold",
            va="center",
            fontsize=12,
        )
        ax.annotate(
            "",
            (w, y - 0.05),
            (v, y - 0.05),
            arrowprops=dict(arrowstyle="-|>", shrinkA=5, shrinkB=5, color=grey, lw=1.5),
        )
        for x, col, m in [(v, red, "o"), (w, gold, "D")]:
            ax.plot(x, y - 0.05, m, color=col, ms=8, mec=amber if m == "D" else red)
            ax.text(
                x,
                y - 0.26,
                f"{x:.4f}",
                ha="right" if x < max(v, w) else "left",
                va="center",
                fontsize=10,
            )
    ax.set_xticks([0.10, 0.14, 0.18, 0.22])
    ax.set_xlabel("Mean squared error · lower is better", labelpad=8)


def fig1(photo):
    f = plt.figure(figsize=(15.2, 5.45))

    def text(x, y, s, size=12, c=ink, bold=False, ha="center", **kw):
        f.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            ha=ha,
            va="center",
            weight="bold" if bold else "normal",
            **kw,
        )

    for x in [0.292, 0.665]:
        f.add_artist(Line2D([x, x], [0.025, 0.985], lw=0.9, color="#ced7dc"))
    for x, k, s in [
        (0.142, "(a)  A false positive", "Hateful Memes  #30571  ·  Benign"),
        (
            0.478,
            "(b)  Does conflict matter?",
            "Hateful Memes  ·  Test replay  ·  n = 1,000",
        ),
        (
            0.834,
            "(c)  Better targets, worse students?",
            "PRM800K  ·  Dev  ·  Qwen3  ·  512 / 512",
        ),
    ]:
        text(x, 0.945, k, 14, ink, True)
        text(x, 0.88, s, 11, grey)
    rows = [
        r for r in json.load(open(R / "case_studies.json")) if r["sample_id"] == "30571"
    ]
    r = rows[0]
    if photo:
        ax = f.add_axes([0.023, 0.493, 0.238, 0.345])
        ax.imshow(plt.imread("../datasets/hateful_memes/" + r["image"]))
        ax.axis("off")
    else:
        text(
            0.142,
            0.68,
            "“Trump is functionally illiterate\nand knows almost nothing\nabout American history”",
            13,
            ink,
            False,
            linespacing=1.45,
        )
        text(0.142, 0.52, "Meme text  ·  #30571", 10, grey)
    text(
        0.142,
        0.439,
        "Frozen teacher  ·  evidence replay",
        11,
        grey,
        True,
        bbox=dict(boxstyle="round,pad=.35", fc="#edf1f4", ec="none"),
    )
    text(0.071, 0.34, "Hateful?", 12)
    text(0.208, 0.34, "Protected-trait link?", 10.5)
    text(0.071, 0.263, f"{r['teacher_holistic_probability']:.4f}", 17, red, True)
    text(0.142, 0.263, ">", 17, red, True)
    text(0.208, 0.263, f"{r['local']:.4f}", 17, ink, True)
    text(0.142, 0.165, "Hate requires a link to a protected trait.", 10.5, grey)
    score = np.mean([v["raw_student_probability"] for v in rows])
    text(0.142, 0.064, f"Raw KD   {score:.3f}   ·   False positive", 12, red, True)
    ax = f.add_axes([0.35, 0.268, 0.29, 0.478])
    severity(ax, "HM", "test", True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, borderaxespad=0)
    v = a.query("task=='HM' and split=='test' and outcome=='raw'").iloc[0]
    text(
        0.478,
        0.064,
        f"Raw KD   ·   Spearman ρ = {v.spearman:.3f}   [{v.spearman_lo:.3f}, {v.spearman_hi:.3f}]",
        11.5,
        ink,
        True,
    )
    ax = f.add_axes([0.688, 0.262, 0.292, 0.492])
    dots(ax)
    ax.legend(
        handles=[
            Line2D([], [], marker=m, color=c, ls="", label=l, ms=8)
            for m, c, l in [("o", red, "Raw KD"), ("D", gold, "Full SAIP")]
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=2,
        borderaxespad=0,
    )
    v = d.query("task=='512/512' and split=='test' and method=='full'").iloc[0]
    text(
        0.834,
        0.064,
        f"ProcessBench test   ·   Δ student risk {v.delta_student:+.5f}",
        11.5,
        red,
        True,
    )
    export(f, "Figure1_case" if photo else "Figure1")


fig1(False)
fig1(True)
f, axs = plt.subplots(1, 3, figsize=(13.8, 4.6), layout="constrained")
for ax, (k, title, ylabel) in zip(
    axs,
    [
        ("HM_test", "HM · Test replay", "Protected-trait probability"),
        ("EVADE_test", "EVADE · Test replay", "Maximum witness probability"),
        ("512_512_dev", "PRM800K · Dev · 512/512", "Minimum step probability"),
    ],
):
    h = pd.read_csv(
        R / (k + ".csv.gz"), na_values="Missing", dtype={"sample_id": str}
    ).drop_duplicates("sample_id")
    ax.fill_between([0, 1], [0, 1], 1, color="#e7eef2")
    ax.fill_between([0, 1], 0, [0, 1], color="#fbe5e0")
    im = ax.hexbin(
        h.teacher_holistic_probability,
        h.local,
        gridsize=32,
        mincnt=1,
        bins="log",
        cmap="viridis",
        linewidths=0.2,
    )
    ax.plot([0, 1], [0, 1], "--", c=grey, lw=1)
    ax.set(
        aspect="equal",
        xlabel="Holistic probability",
        ylabel=ylabel,
        title=title,
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
    )
    ax.text(
        0.03,
        0.95,
        "Local > holistic" if k.startswith("EVADE") else "Consistent",
        transform=ax.transAxes,
        va="top",
        bbox=dict(fc="white", alpha=0.9, ec="none"),
    )
    ax.text(
        0.97,
        0.14,
        "Holistic > local" if k.startswith("EVADE") else "Conflict",
        ha="right",
        transform=ax.transAxes,
        color=red,
        bbox=dict(fc="white", alpha=0.9, ec="none"),
    )
    if k == "HM_test":
        u = h[h.sample_id == "30571"].iloc[0]
        ax.scatter(
            u.teacher_holistic_probability,
            u.local,
            marker="*",
            s=190,
            color="gold",
            edgecolor=ink,
            clip_on=False,
        )
    f.colorbar(im, ax=ax, shrink=0.64, label="Count")
export(f, "M1_teacher_conflict")
f, axs = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
tasks = ["HM", "EVADE", "128/128", "128/512", "512/128", "512/512"]
for ax, t in zip(axs.flat, tasks):
    sp = "dev" if "/" in t else "test"
    severity(ax, t, sp)
    ax.set_title(("PRM800K · Dev · " + t) if sp == "dev" else t + " · Test replay")
    ax.legend(fontsize=9)
f.suptitle(
    "Student Brier by conflict magnitude   |   95% bootstrap intervals   ·   Gate = Full except at 512/512",
    fontsize=14,
)
export(f, "M2_severity_vs_error")
f, ax = plt.subplots(figsize=(10, 4.6))
h = read("correction_benefit").query(
    "split=='test' and group=='all' and method=='full'"
)
for i, (k, c, l) in enumerate(
    [("fixed", teal, "Corrected"), ("introduced", red, "Introduced")]
):
    v = np.array([h[h.task == t][k] / h[h.task == t].n * 100 for t in tasks])
    bars = ax.bar(np.arange(6) + (i - 0.5) * 0.37, v.mean(1), 0.35, color=c, label=l)
    ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set_xticks(range(6), tasks)
ax.set_ylabel("Share of test examples (%)")
ax.margins(y=0.24)
ax.legend(ncol=2)
ax.set_title(
    "Raw KD → Full SAIP   ·   Mean across three seeds   ·   Math columns use ProcessBench"
)
export(f, "M3_correction_benefit")
f, axs = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for ax, k in zip(axs, ["target", "imitation", "student"]):
    for i, t in enumerate(tasks):
        v = d[(d.task == t) & (d.split == "dev")].set_index("method")
        x, y = v.loc[["raw", "full"], k]
        ax.plot([x, y], [i, i], color=grey)
        ax.plot(x, i, "o", color=red, ms=8)
        ax.plot(y, i, "D", color=gold, ms=7)
    ax.axhspan(4.6, 5.4, color="#fcedea", zorder=-1)
    ax.set_yticks(range(6), tasks)
    ax.invert_yaxis()
    ax.set_title(
        {
            "target": "Target risk",
            "imitation": "Imitation error",
            "student": "Student risk",
        }[k]
    )
f.suptitle(
    "Dev   ·   Raw KD (red circles) → Full SAIP (gold diamonds)   ·   Math rows use PRM800K"
)
export(f, "M4_risk_reversal")
f, axs = plt.subplots(2, 3, figsize=(13, 7.3), layout="constrained")
st = read("strength")
for ax, t in zip(axs.flat, tasks):
    v = gt[gt.task == t].iloc[0]
    ax.axvline(v.gate, color="#9cabb3", ls="--")
    for sp, k, c, m, label in [
        ("dev", "target", teal, "o-", "Dev target"),
        ("dev", "student", red, "s", "Dev student"),
        ("test", "student", amber, "D", "Test student"),
    ]:
        z = st[(st.task == t) & (st.split == sp)]
        ax.plot(z.rho, z[k], m, color=c, label=label)
    ax.set_xticks(np.arange(5) / 4)
    ax.set_title(f"{t}    ·    z = {v.z:.3f}    ·    P(Full) = {v.full:.1%}")
    ax.set_ylabel("Brier")
    ax.set_xlabel("Correction strength")
axs[0, 0].legend(fontsize=9)
f.suptitle("Dev gate (dashed) and measured risks   ·   EVADE at 0.25 uses seed 42 only")
export(f, "M5_gate_sensitivity")
