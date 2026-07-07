"""Consolidate perturbed-chain robustness summaries for report insertion."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "results" / "extensions"
DETAIL_PATH = ROOT / "results" / "summary" / "perturbed_robustness_detailed.csv"
COMPACT_PATH = ROOT / "results" / "summary" / "perturbed_robustness_compact.csv"

METHOD_ORDER = ["none", "generic", "mfpt", "finite_depth", "shortest_path"]
METHOD_SHORT = {
    "none": "none",
    "generic": "gen",
    "mfpt": "MFPT",
    "finite_depth": "FD",
    "shortest_path": "SP",
}


def _load() -> pd.DataFrame:
    frames = []
    for perturbation in ["soft", "medium", "hard"]:
        path = INPUT_DIR / f"perturbed_chain_{perturbation}_summary.csv"
        df = pd.read_csv(path)
        df["perturbation"] = perturbation
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["budget"] = out["budget"].astype(int)
    out["auc_over_depth"] = out["auc_over_depth"].astype(float)
    out["acc_at_4"] = out["acc_at_4"].astype(float)
    out["acc_at_6"] = out["acc_at_6"].astype(float)
    return out[
        [
            "perturbation",
            "budget",
            "method",
            "critical_depth_label",
            "auc_over_depth",
            "acc_at_4",
            "acc_at_6",
            "num_graphs",
            "num_train_seeds",
        ]
    ].sort_values(
        ["perturbation", "budget", "method"],
        key=lambda col: col.map({m: i for i, m in enumerate(METHOD_ORDER)}) if col.name == "method" else col,
    )


def _compact(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (perturbation, budget), panel in detail.groupby(["perturbation", "budget"]):
        ranked = panel.sort_values("auc_over_depth", ascending=False).reset_index(drop=True)
        best = ranked.iloc[0]
        runner_up = ranked.iloc[1]
        auc_summary = " > ".join(
            f"{METHOD_SHORT[row.method]} {row.auc_over_depth:.2f}" for row in ranked.itertuples()
        )
        acc6_summary = " > ".join(
            f"{METHOD_SHORT[row.method]} {row.acc_at_6:.2f}"
            for row in ranked.sort_values("acc_at_6", ascending=False).itertuples()
        )
        rows.append(
            {
                "perturbation": perturbation,
                "budget": int(budget),
                "best_method_by_auc": best["method"],
                "best_auc": float(best["auc_over_depth"]),
                "best_critical_depth_label": best["critical_depth_label"],
                "best_acc_at_6": float(best["acc_at_6"]),
                "runner_up_method_by_auc": runner_up["method"],
                "runner_up_auc": float(runner_up["auc_over_depth"]),
                "auc_margin_to_runner_up": float(best["auc_over_depth"] - runner_up["auc_over_depth"]),
                "auc_summary": auc_summary,
                "acc_at_6_summary": acc6_summary,
            }
        )
    return pd.DataFrame(rows).sort_values(["perturbation", "budget"]).reset_index(drop=True)


def main() -> None:
    DETAIL_PATH.parent.mkdir(parents=True, exist_ok=True)
    detail = _load()
    compact = _compact(detail)
    detail.to_csv(DETAIL_PATH, index=False)
    compact.to_csv(COMPACT_PATH, index=False)
    print(f"Wrote {DETAIL_PATH.relative_to(ROOT)}")
    print(f"Wrote {COMPACT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
