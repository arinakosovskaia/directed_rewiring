"""Generate a compact budget-span phase diagram from raw span-ablation CSVs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_GLOB = "k6_backward_span*_r5_10seeds.csv"
INPUT_DIR = ROOT / "results" / "span_ablation_main"
SUMMARY_PATH = ROOT / "results" / "summary" / "budget_span_phase_diagram.csv"
FIG_PDF = ROOT / "figures" / "budget_span_phase_diagram.pdf"
FIG_PNG = ROOT / "figures" / "budget_span_phase_diagram.png"

METHOD_ORDER = ["none", "generic", "mfpt", "finite_depth", "shortest_path"]
METHOD_LABEL = {
    "none": "none",
    "generic": "closeness",
    "mfpt": "MFPT",
    "finite_depth": "finite-depth",
    "shortest_path": "shortest-path",
}
METHOD_COLOR = {
    "none": "#5b5b5b",
    "generic": "#cc7a00",
    "mfpt": "#0072b2",
    "finite_depth": "#2ca02c",
    "shortest_path": "#d62728",
}


def _trapezoid_auc(values: np.ndarray, depths: np.ndarray) -> float:
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(values, depths))
    return float(np.trapz(values, depths))


def _critical_depth_label(group: pd.DataFrame) -> str:
    means = group.groupby("depth", as_index=False)["accuracy"].mean().sort_values("depth")
    reached = means.loc[means["accuracy"] >= 0.9, "depth"]
    if reached.empty:
        return ">12"
    return str(int(reached.iloc[0]))


def _summarize() -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(INPUT_DIR.glob(INPUT_GLOB))]
    if not frames:
        raise FileNotFoundError(f"No input files matched {INPUT_DIR / INPUT_GLOB}")

    df = pd.concat(frames, ignore_index=True)
    df = df[df["method"].isin(METHOD_ORDER)].copy()
    df["span_limit"] = df["span_limit"].astype(int)
    df["budget_blocks"] = df["budget_blocks"].astype(int)
    df["depth"] = df["depth"].astype(int)
    df["accuracy"] = df["accuracy"].astype(float)

    rows = []
    for (span, budget, method), group in df.groupby(["span_limit", "budget_blocks", "method"]):
        means = group.groupby("depth", as_index=False)["accuracy"].mean().sort_values("depth")
        auc = _trapezoid_auc(means["accuracy"].to_numpy(), means["depth"].to_numpy())
        row = {
            "span_limit": int(span),
            "budget_blocks": int(budget),
            "method": method,
            "critical_depth_label": _critical_depth_label(group),
            "auc_over_depth": auc,
            "acc_at_4": float(means.loc[means["depth"] == 4, "accuracy"].iloc[0]),
            "acc_at_6": float(means.loc[means["depth"] == 6, "accuracy"].iloc[0]),
        }
        rows.append(row)

    summary = pd.DataFrame(rows).sort_values(
        ["span_limit", "budget_blocks", "method"],
        key=lambda col: col.map({m: i for i, m in enumerate(METHOD_ORDER)}) if col.name == "method" else col,
    )
    return summary


def _annotate_best(ax: plt.Axes, panel: pd.DataFrame) -> None:
    best = (
        panel.sort_values(["budget_blocks", "auc_over_depth"], ascending=[True, False])
        .groupby("budget_blocks", as_index=False)
        .first()
    )
    for _, row in best.iterrows():
        ax.scatter(
            row["budget_blocks"],
            row["auc_over_depth"],
            s=28,
            color=METHOD_COLOR[row["method"]],
            edgecolors="white",
            linewidths=0.4,
            zorder=5,
        )


def _plot(summary: pd.DataFrame) -> None:
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    spans = sorted(summary["span_limit"].unique())
    fig, axes = plt.subplots(1, len(spans), figsize=(11.2, 3.6), sharey=True, constrained_layout=True)
    if len(spans) == 1:
        axes = [axes]

    for ax, span in zip(axes, spans):
        panel = summary[summary["span_limit"] == span]
        for method in METHOD_ORDER:
            method_df = panel[panel["method"] == method].sort_values("budget_blocks")
            ax.plot(
                method_df["budget_blocks"],
                method_df["auc_over_depth"],
                marker="o",
                linewidth=2,
                markersize=4,
                color=METHOD_COLOR[method],
                label=METHOD_LABEL[method],
            )
        _annotate_best(ax, panel)
        ax.set_title(f"span $={span}$")
        ax.set_xlabel("Budget $b$")
        ax.set_xticks(sorted(panel["budget_blocks"].unique()))
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("AUC over depth")
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Constrained budget-span phase diagram: $K=6$, $r=5$", fontsize=12)
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary = _summarize()
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)
    _plot(summary)
    print(f"Wrote {SUMMARY_PATH.relative_to(ROOT)}")
    print(f"Wrote {FIG_PDF.relative_to(ROOT)}")
    print(f"Wrote {FIG_PNG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
