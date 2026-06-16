"""Compute calibration / risk-coverage / AUROC / AUPRC tables from formal patient-external predictions.

This script reuses the canonical method→path map from ``scripts.export_bspc_p0_tables``
so that the new tables stay consistent with the BSPC P0 main table.

Outputs (under ``docs/paper/sprint_2026_05_15/outputs``):

- ``calibration_main_table.csv``      A3: ECE / Brier / NLL per target × method, mean/std over 3 seeds.
- ``calibration_run_level.csv``       A3 raw: per-seed calibration metrics for traceability.
- ``risk_coverage_per_run.csv``       A4 raw: coverage→retained accuracy per run.
- ``risk_coverage_pooled.csv``        A4 main: pooled risk-coverage curve aggregated across all 5 targets per method.
- ``aurc_summary.csv``                A4: AURC per target × method (lower is better).
- ``risk_coverage.png``               A4 figure: pooled risk-coverage curves (4 methods).
- ``main_table_with_auroc_auprc.csv`` A7: per-target × method mean/std AUROC + AUPRC + BACC.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_bspc_p0_tables import (  # type: ignore
    MAIN_METHODS,
    SEEDS,
    TARGETS,
    _patient_metric_paths,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COVERAGE_GRID = np.round(np.arange(0.50, 1.001, 0.05), 2)


def predictions_for(method: str, target: str, seed: str) -> Path:
    """Locate the formal patient-external predictions.csv for one run.

    The convention follows the layout of the canonical patient_metric_paths:
    ``<batch>/runs/<run_name>_formal/predictions.csv``.
    """
    metric_path = _patient_metric_paths(method, target)
    batch_root = metric_path.parents[2]  # batch_runs/<task>/
    run_dir_name = _run_dir(method, target, seed)
    return batch_root / "runs" / run_dir_name / "predictions.csv"


def _run_dir(method: str, target: str, seed: str) -> str:
    target_lower = target.lower()
    if method == "source_only":
        return f"{target_lower}_mobilenet_v3_large_source_only_seed{seed}_formal"
    if method == "dann":
        return f"{target_lower}_mobilenet_v3_large_dann_seed{seed}_formal"
    if method == "cdan":
        return f"{target_lower}_mobilenet_v3_large_cdan_seed{seed}_formal"
    if method == "clada":
        return f"{target_lower}_mobilenet_v3_large_clada_seed{seed}_formal"
    raise ValueError(f"unsupported method: {method}")


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.maximum(probs, 1.0 - probs)
    predictions = (probs >= 0.5).astype(int)
    correctness = (predictions == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if not mask.any():
            continue
        weight = mask.mean()
        ece += weight * abs(correctness[mask].mean() - confidences[mask].mean())
    return float(ece)


def aurc(confidences: np.ndarray, correctness: np.ndarray) -> float:
    """Area Under the Risk-Coverage curve (lower is better).

    Standard definition (Geifman & El-Yaniv, NeurIPS 2017):
    sort by confidence descending, compute cumulative error rate at each
    coverage level, then take the mean.
    """
    order = np.argsort(-confidences, kind="stable")
    sorted_correct = correctness[order]
    n = len(sorted_correct)
    if n == 0:
        return float("nan")
    cum_correct = np.cumsum(sorted_correct)
    coverage = np.arange(1, n + 1) / n
    risk = 1.0 - cum_correct / np.arange(1, n + 1)
    # Trapezoidal integration over coverage in [1/n, 1].
    return float(np.trapezoid(risk, coverage))


def load_run(method: str, target: str, seed: str) -> pd.DataFrame:
    path = predictions_for(method, target, seed)
    if not path.exists():
        raise FileNotFoundError(f"missing predictions: {path}")
    df = pd.read_csv(path)
    df["method"] = method
    df["target"] = target
    df["seed"] = seed
    return df


def main() -> None:
    calibration_rows = []
    risk_rows = []
    aurc_rows = []
    main_table_rows = []

    for target in TARGETS:
        for method in MAIN_METHODS:
            per_seed_metrics = []
            pooled_probs = []
            pooled_labels = []
            for seed in SEEDS:
                df = load_run(method, target, seed)
                labels = df["label"].to_numpy(dtype=int)
                probs = np.clip(df["probability"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
                preds = (probs >= 0.5).astype(int)
                confidences = np.maximum(probs, 1.0 - probs)
                correctness = (preds == labels).astype(float)
                n_pos = int(labels.sum())
                n_neg = int((1 - labels).sum())
                tp = int(((preds == 1) & (labels == 1)).sum())
                tn = int(((preds == 0) & (labels == 0)).sum())
                sens = tp / max(n_pos, 1)
                spec = tn / max(n_neg, 1)
                bacc = 0.5 * (sens + spec)

                ece = expected_calibration_error(labels, probs)
                brier = float(brier_score_loss(labels, probs))
                nll = float(log_loss(labels, probs, labels=[0, 1]))
                au_roc = (
                    float(roc_auc_score(labels, probs)) if n_pos and n_neg else float("nan")
                )
                au_prc = (
                    float(average_precision_score(labels, probs)) if n_pos else float("nan")
                )
                au_rc = aurc(confidences, correctness)

                calibration_rows.append(
                    dict(
                        target=target,
                        method=method,
                        seed=seed,
                        n=int(len(labels)),
                        ece=ece,
                        brier=brier,
                        nll=nll,
                        bacc=bacc,
                        auroc=au_roc,
                        auprc=au_prc,
                        aurc=au_rc,
                    )
                )

                # risk-coverage at fixed coverage grid
                order = np.argsort(-confidences, kind="stable")
                sorted_labels = labels[order]
                sorted_probs = probs[order]
                sorted_correct = correctness[order]
                n = len(labels)
                for cov in COVERAGE_GRID:
                    keep = max(1, int(round(cov * n)))
                    kl = sorted_labels[:keep]
                    kp = sorted_probs[:keep]
                    kc = sorted_correct[:keep]
                    accept_pred = (kp >= 0.5).astype(int)
                    pos = int(kl.sum())
                    neg = int((1 - kl).sum())
                    tp = int(((accept_pred == 1) & (kl == 1)).sum())
                    tn = int(((accept_pred == 0) & (kl == 0)).sum())
                    sens_k = tp / max(pos, 1)
                    spec_k = tn / max(neg, 1)
                    bacc_k = 0.5 * (sens_k + spec_k)
                    risk_rows.append(
                        dict(
                            target=target,
                            method=method,
                            seed=seed,
                            coverage=float(cov),
                            retained=keep,
                            retained_accuracy=float(kc.mean()),
                            retained_balanced_accuracy=float(bacc_k),
                            error_rate=float(1.0 - kc.mean()),
                        )
                    )

                pooled_probs.append(probs)
                pooled_labels.append(labels)
                per_seed_metrics.append(
                    dict(bacc=bacc, auroc=au_roc, auprc=au_prc, aurc=au_rc, ece=ece, brier=brier, nll=nll)
                )

            agg = pd.DataFrame(per_seed_metrics)
            row = dict(target=target, method=method, n_runs=len(SEEDS))
            for col in ("bacc", "auroc", "auprc", "aurc", "ece", "brier", "nll"):
                row[f"{col}_mean"] = float(agg[col].mean())
                row[f"{col}_std"] = float(agg[col].std(ddof=1)) if len(agg) > 1 else 0.0
            main_table_rows.append(row)

            # AURC pooled across the three seeds (treating them as one large set)
            pooled_probs_arr = np.concatenate(pooled_probs)
            pooled_labels_arr = np.concatenate(pooled_labels)
            pooled_conf = np.maximum(pooled_probs_arr, 1.0 - pooled_probs_arr)
            pooled_pred = (pooled_probs_arr >= 0.5).astype(int)
            pooled_correct = (pooled_pred == pooled_labels_arr).astype(float)
            aurc_rows.append(
                dict(
                    target=target,
                    method=method,
                    aurc_pooled=aurc(pooled_conf, pooled_correct),
                    aurc_mean_over_seeds=float(agg["aurc"].mean()),
                    aurc_std_over_seeds=float(agg["aurc"].std(ddof=1)) if len(agg) > 1 else 0.0,
                )
            )

    pd.DataFrame(calibration_rows).to_csv(OUTPUT_DIR / "calibration_run_level.csv", index=False)
    pd.DataFrame(risk_rows).to_csv(OUTPUT_DIR / "risk_coverage_per_run.csv", index=False)
    pd.DataFrame(aurc_rows).to_csv(OUTPUT_DIR / "aurc_summary.csv", index=False)

    main_table = pd.DataFrame(main_table_rows)
    main_table.to_csv(OUTPUT_DIR / "main_table_with_auroc_auprc.csv", index=False)

    # Calibration main aggregate (mean/std per target × method).
    calib_df = pd.DataFrame(calibration_rows)
    cal_agg = (
        calib_df.groupby(["target", "method"], as_index=False)
        .agg(
            n_runs=("seed", "nunique"),
            ece_mean=("ece", "mean"),
            ece_std=("ece", "std"),
            brier_mean=("brier", "mean"),
            brier_std=("brier", "std"),
            nll_mean=("nll", "mean"),
            nll_std=("nll", "std"),
        )
        .fillna(0.0)
    )
    cal_agg.to_csv(OUTPUT_DIR / "calibration_main_table.csv", index=False)

    # Pool risk-coverage across the 5 targets per method × coverage.
    rc_df = pd.DataFrame(risk_rows)
    pooled = (
        rc_df.groupby(["method", "coverage"], as_index=False)
        .agg(
            retained_accuracy=("retained_accuracy", "mean"),
            retained_balanced_accuracy=("retained_balanced_accuracy", "mean"),
            error_rate=("error_rate", "mean"),
            n_runs=("seed", "count"),
        )
    )
    pooled.to_csv(OUTPUT_DIR / "risk_coverage_pooled.csv", index=False)

    _plot_pooled_risk_coverage(pooled, OUTPUT_DIR / "risk_coverage.png")

    print(f"wrote outputs to {OUTPUT_DIR}")


def _plot_pooled_risk_coverage(pooled: pd.DataFrame, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    method_order = ["source_only", "dann", "cdan", "clada"]
    colors = {"source_only": "#999999", "dann": "#1f77b4", "cdan": "#ff7f0e", "clada": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for method in method_order:
        sub = pooled[pooled["method"] == method].sort_values("coverage")
        ax.plot(
            sub["coverage"],
            1.0 - sub["retained_balanced_accuracy"],
            marker="o",
            markersize=3.5,
            linewidth=1.4,
            color=colors[method],
            label=method,
        )
    ax.set_xlabel("Coverage")
    ax.set_ylabel("1 − retained BACC")
    ax.set_title("Risk-Coverage (pooled across 5 targets, 3 seeds)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
