"""Plot the paper's quantities using local reports and the analytic curves of Section 3."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import joint_projection, kl_trust_weight

NAVY = "#193851"
TEAL = "#007d75"
BLUE = "#4267ad"
RUST = "#be5626"
LIGHT = "#d9e6eb"


def save(fig, path):
    fig.savefig(
        path,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.15,
        metadata={"Date": None, "Creator": "SafeProj"},
    )
    plt.close(fig)


def mechanism(path, gate=None, label=None):
    """Figure 3. A development report adds the middle risk panel."""
    fig, axes = plt.subplots(
        1, 3 if gate else 2, figsize=(12 if gate else 8, 3.55), layout="constrained"
    )
    v, a = 0.8, 0.28

    def z(x):
        return np.log(x / (1 - x))

    project, _ = joint_projection(z(v), [z(a)], 1.0, 0.85, "SINGLE")
    x = np.linspace(0.0, 1.0, 401)
    ax = axes[0]
    ax.fill_between(x, x, color=LIGHT)
    ax.plot(x, x, c=NAVY, lw=1)
    ax.plot([a, project], [v, project], c=RUST, lw=2)
    ax.scatter([a, project], [v, project], c=[RUST, TEAL], s=65, zorder=3)
    ax.text(a + 0.04, v, "Raw  0.80", color=RUST, va="center")
    mid = ((a + project) / 2, (v + project) / 2)
    ax.scatter([mid[0]], [mid[1]], color=BLUE, s=44, zorder=4)
    ax.text(mid[0] + 0.045, mid[1], f"Half  {mid[1]:.2f}", color=BLUE, va="center")
    ax.text(project + 0.035, project - 0.05, f"Full  {project:.2f}", color=TEAL)
    ax.set(
        xlabel="Protected-trait score",
        ylabel="Verdict",
        title="Joint projection",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    if gate:
        ax = axes[1]
        r0, r1, d = (gate[k] for k in ("risk_q0", "risk_q1", "direction_energy"))
        base = (1 - x) * r0 + x * r1
        ax.plot(x, base - x * (1 - x) * d, label="Dev Brier", c=BLUE)
        ax.plot(x, base + 0.5 * x * x * d, label="Proximal objective", c=TEAL)
        ax.axvline(gate["rho_prox"], c=TEAL, ls="--", lw=1.3)
        ax.axvline(np.clip(gate["gamma"], 0, 1), c=BLUE, ls=":", lw=1.3)
        ax.legend(loc="best", framealpha=1, edgecolor="none", fontsize=9)
        ax.set(xlabel="Correction strength", title=label or "Dev gate", xlim=(0, 1))
    ax = axes[-1]
    trust = kl_trust_weight(x, np.full_like(x, 0.85))
    ax.plot(x, trust, c=TEAL, lw=2.5)
    ax.scatter([0.85], [1.0], s=44, c=RUST, zorder=3)
    ax.annotate(
        "Raw  0.85",
        (0.85, 0.97),
        xytext=(0.83, 0.67),
        ha="center",
        color=RUST,
        arrowprops={"arrowstyle": "-", "color": RUST, "lw": 1},
    )
    ax.set(
        title="KLTrust",
        xlabel="Locked target",
        ylabel="Evidence weight",
        xlim=(0, 1),
        ylim=(0, 1.06),
    )
    save(fig, path)


def bars(ax, labels, series, title, unit=1.0):
    x = np.arange(len(labels))
    width = 0.78 / len(series)
    for i, (name, vals, color) in enumerate(series):
        offset = i - (len(series) - 1) / 2
        ax.bar(x + width * offset, unit * np.asarray(vals), width * 0.94, color=color, label=name)
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    ax.margins(y=0.14)


def render(out, studies, gates, risks, costs, *, curve=None):
    with plt.rc_context(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "SafeProj",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "text.color": NAVY,
            "axes.edgecolor": NAVY,
            "axes.labelcolor": NAVY,
            "font.size": 10,
            "axes.titlesize": 12,
        }
    ):
        label = curve or next(iter(gates), None)
        mechanism(out / "mechanism.svg", gates.get(label), label)
        if any(g.get("rule_share") is not None for g in gates.values()):
            shares = {s: g["rule_share"] for s, g in gates.items() if g["rule_share"] is not None}
            fig, ax = plt.subplots(figsize=(7, 1.65 + 0.47 * len(shares)), layout="constrained")
            vals = 100 * np.array(list(shares.values()))
            ax.barh(list(shares), vals, color=TEAL, label="Rules correct")
            ax.barh(list(shares), 100 - vals, left=vals, color=BLUE, label="Verdict correct")
            ax.axvline(50, color="white", ls="--")
            for j, q in enumerate(vals):
                if q > 9:
                    ax.text(q / 2, j, f"{q:.0f}%", color="white", va="center", ha="center")
                if q < 91:
                    ax.text(
                        (q + 100) / 2, j, f"{100 - q:.0f}%", color="white", va="center", ha="center"
                    )
            ax.set(
                xlim=(0, 100),
                title="Who wins Dev disagreements?",
                xlabel="Share of disagreements (%)",
            )
            ax.invert_yaxis()
            ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False)
            save(fig, out / "conflicts.svg")
        if risks:
            fig, ax = plt.subplots(figsize=(8, 2 + 0.55 * len(risks)), layout="constrained")
            y = np.arange(len(risks))
            pos = np.zeros(len(y))
            neg = np.zeros(len(y))
            for metric, c in (("target", BLUE), ("imitation", TEAL), ("cross", RUST)):
                values = np.array([r[metric] for r in risks.values()])
                ax.barh(
                    y,
                    values,
                    left=np.where(values > 0, pos, neg),
                    label=metric.capitalize(),
                    color=c,
                )
                pos += values.clip(min=0)
                neg += values.clip(max=0)
            ax.axvline(0, c=NAVY, lw=0.8)
            ax.scatter(
                [r["student"] for r in risks.values()],
                y,
                marker="D",
                s=50,
                c=NAVY,
                label="Net",
                zorder=4,
            )
            ax.set_yticks(y, list(risks))
            ax.set(
                xlabel="Change in Dev Brier relative to baseline",
                title="Student risk decomposition",
            )
            ax.invert_yaxis()
            ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
            save(fig, out / "risk.svg")
        for chart, filename, title in (
            ("direct", "students", "Direct-KD"),
            ("online", "online", "Four-rollout OPCD"),
        ):
            subset = {}
            for name, r in studies.items():
                methods = r["methods"]
                if chart == "online":
                    other = next((k for k in ("safeproj-opcd", "full-opcd") if k in methods), None)
                    if "vanilla-opcd" in methods and other:
                        subset[name] = [methods["vanilla-opcd"], methods[other]]
                elif "raw" in methods and "tier" in methods:
                    rigid = next(
                        (k for k in ("product-and", "noisy-or-legacy", "noisy-or") if k in methods),
                        None,
                    )
                    subset[name] = [methods["raw"], methods["tier"], methods.get(rigid)]
            if not subset:
                continue
            legends = (
                ["Vanilla OPCD", "SafeProj OPCD"] if chart == "online" else ["Raw KD", "SafeProj"]
            )
            if chart == "direct" and all(v[2] is not None for v in subset.values()):
                legends.append("Rule pooling")
            fig, axes = plt.subplots(
                1, 2, figsize=(max(8, 2.3 * len(subset)), 4), layout="constrained"
            )
            for ax, key, scale, label in [
                (axes[0], "auroc", 100, "AUROC (%)"),
                (axes[1], "brier", 1, "Brier"),
            ]:
                series = [
                    (legend, [r[i]["mean"][key] for r in subset.values()], (BLUE, TEAL, RUST)[i])
                    for i, legend in enumerate(legends)
                ]
                bars(ax, list(subset), series, f"{title} · {label}", scale)
            save(fig, out / (filename + ".svg"))
        timed = {k: r["mean_s"] for k, r in costs.items() if "mean_s" in r}
        if timed:
            fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(timed)), 3.8), layout="constrained")
            bars(
                ax,
                list(timed),
                [("Seconds / example", list(timed.values()), TEAL)],
                "Measured run time",
            )
            save(fig, out / "cost.svg")
        points = []
        for name, report in studies.items():
            for method, stats in report["methods"].items():
                timing = costs.get(f"{name}/{method}", costs.get(name, {}))
                if timing.get("kind") == "cache" and timing.get("mean_s") is not None:
                    if method in ("teacher", "zero-shot"):
                        continue
                    points.append(
                        (
                            timing["mean_s"],
                            100 * stats["mean"]["auroc"],
                            f"{name} / {method}",
                            method,
                        )
                    )
        if points:
            fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
            for t, auc, label, method in points:
                ax.scatter([t], [auc], c=TEAL if method == "tier" else BLUE, s=56)
                ax.annotate(label, (t, auc), xytext=(5, 5), textcoords="offset points", fontsize=8)
            ax.set(
                xlabel="Cache seconds per example",
                ylabel="Test AUROC (%)",
                title="Teacher budget and student ranking",
            )
            ax.margins(x=0.24, y=0.2)
            save(fig, out / "budget.svg")
