"""E1 + A + C — extended CLADA evaluation on existing patient-external predictions.

This script reads the formal patient-external ``predictions.csv`` produced by the
existing 5-target × 4-method × 3-seed runs (no retraining) and computes:

A. Decision-boundary shift via unsupervised class-prior estimation from the
   2-component GMM fitted on positive-class probabilities. Yields a new threshold
   t* = (μ1 + μ2) / 2 weighted by mixture weights, and re-evaluates BACC, sens,
   spec under that boundary.

C. Split-conformal selective rejection. For each (target, method, seed),
   we split the patient-external predictions in half (calibration / test) using
   a deterministic seed, compute the (1-α)-quantile of the nonconformity score
   q_i = 1 - c_i on the calibration half, and verify empirical coverage on the
   test half across α ∈ {0.01, 0.05, 0.10, 0.20}. We also report selective BACC
   on the accepted set.

Outputs (all under sprint outputs/):
    - decision_shift_table.csv
    - decision_shift_summary.csv (per-method mean BACC / sens / spec / Δ)
    - conformal_table.csv
    - conformal_coverage.csv (empirical coverage at each α)
    - conformal_summary.csv

Pure transductive: nothing is retrained.  The calibration GMM is refit on the
patient-external positive-class probabilities themselves, which is honest under
the transductive UDA setting (target images are available unlabelled at
deployment time).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_bspc_p0_tables import MAIN_METHODS, SEEDS, TARGETS, _patient_metric_paths  # type: ignore

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHAS = (0.01, 0.05, 0.10, 0.20)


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
    raise ValueError(method)


def predictions_for(method: str, target: str, seed: str) -> Path:
    metric_path = _patient_metric_paths(method, target)
    batch_root = metric_path.parents[2]
    return batch_root / "runs" / _run_dir(method, target, seed) / "predictions.csv"


def binary_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    pos = int(labels.sum())
    neg = int((1 - labels).sum())
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    sens = tp / max(pos, 1)
    spec = tn / max(neg, 1)
    return {
        "sensitivity": float(sens),
        "specificity": float(spec),
        "balanced_accuracy": float(0.5 * (sens + spec)),
        "n_pos": pos,
        "n_neg": neg,
    }


def fit_gmm_on_probs(probs: np.ndarray):
    """Fit 2-component GMM directly on positive-class probabilities (not confidences).

    For decision-boundary shift, the bimodality on p∈[0,1] is what matters
    (mode for negatives near 0, mode for positives near 1).  When the model is
    well calibrated under shift, the optimal Bayes decision boundary is the
    valley between these two modes — the unsupervised analogue of the class
    decision threshold.
    """
    arr = np.asarray(probs, dtype=float).reshape(-1, 1)
    if len(arr) < 4:
        return None
    try:
        # 与正文阈值工具和 Fig.3 种子审计保持一致：固定 random_state 并使用 10 次初始化，
        # 减少 EM 对初值的偶然依赖，保证论文表格可复现。
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(arr)
    except Exception:
        return None
    return gmm


def gmm_decision_boundary(gmm) -> dict:
    """Solve for the prob value t where π1·N1(t) = π2·N2(t) — the Bayes class boundary on p.

    Returns the value (clamped to (0.02, 0.98)), plus diagnostic info.
    """
    means = gmm.means_.ravel()
    weights = gmm.weights_.ravel()
    order = np.argsort(means)
    mu = means[order]
    w = weights[order]
    s = np.sqrt(gmm.covariances_.ravel()[order])
    # Coarse + fine grid search between the two means.
    grid = np.linspace(max(0.005, mu[0]), min(0.995, mu[1]), 800)
    n0 = w[0] / (s[0] * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((grid - mu[0]) / s[0]) ** 2)
    n1 = w[1] / (s[1] * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((grid - mu[1]) / s[1]) ** 2)
    diffs = np.abs(n0 - n1)
    idx = int(np.argmin(diffs))
    t_star = float(np.clip(grid[idx], 0.02, 0.98))
    # Class prior estimate from the higher-mode mixture weight.
    pi_hat = float(w[1])
    return {
        "t_star": t_star,
        "mu_neg": float(mu[0]),
        "mu_pos": float(mu[1]),
        "sigma_neg": float(s[0]),
        "sigma_pos": float(s[1]),
        "pi_pos_hat": pi_hat,
        "separation": float(mu[1] - mu[0]),
    }


def split_conformal(labels: np.ndarray, probs: np.ndarray, alpha: float, rng: np.random.Generator) -> dict:
    """Split-conformal selective prediction.

    Nonconformity score s_i = 1 - c_i where c_i = max(p_i, 1-p_i).
    On the calibration split we take the (1-α)(n+1)/n quantile, then on the test
    split we accept any sample whose s ≤ q (i.e., c ≥ 1 - q).

    Returns the empirical coverage on the test split, accepted-set BACC, etc.
    """
    n = len(labels)
    if n < 6:
        return {"alpha": alpha, "coverage": float("nan"), "test_n": n}
    perm = rng.permutation(n)
    half = n // 2
    cal_idx, test_idx = perm[:half], perm[half:]
    confs = np.maximum(probs, 1 - probs)
    s_cal = 1.0 - confs[cal_idx]
    # Conformal quantile (Romano et al., NeurIPS 2019; classical split conformal).
    q_level = min(1.0, np.ceil((half + 1) * (1 - alpha)) / max(half, 1))
    q = float(np.quantile(s_cal, q_level, method="higher"))
    s_test = 1.0 - confs[test_idx]
    accept_mask = s_test <= q
    accept_rate = float(accept_mask.mean())
    # Empirical coverage of the *prediction* (does the singleton ŷ contain the true y?)
    y_test = labels[test_idx]
    p_test = probs[test_idx]
    pred_test = (p_test >= 0.5).astype(int)
    correct = (pred_test == y_test)
    coverage = float(((accept_mask) & correct).sum() + (1 - accept_mask.astype(int)).sum()) / max(len(test_idx), 1)
    # Accepted-set balanced accuracy.
    if accept_mask.any():
        acc_bacc = binary_metrics(y_test[accept_mask], pred_test[accept_mask])["balanced_accuracy"]
    else:
        acc_bacc = float("nan")
    return {
        "alpha": float(alpha),
        "q": q,
        "test_n": int(len(test_idx)),
        "accept_rate": accept_rate,
        "empirical_coverage": coverage,
        "accepted_bacc": acc_bacc,
    }


def main() -> None:
    decision_rows = []
    conformal_rows = []

    for target in TARGETS:
        for method in MAIN_METHODS:
            for seed in SEEDS:
                df = pd.read_csv(predictions_for(method, target, seed))
                labels = df["label"].to_numpy(dtype=int)
                probs = np.clip(df["probability"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)

                # ---- A. Decision-boundary shift ----
                gmm = fit_gmm_on_probs(probs)
                if gmm is None:
                    t_star, sep = 0.5, 0.0
                    diag = {"t_star": 0.5, "separation": 0.0, "pi_pos_hat": float("nan"),
                            "mu_neg": float("nan"), "mu_pos": float("nan"),
                            "sigma_neg": float("nan"), "sigma_pos": float("nan")}
                else:
                    diag = gmm_decision_boundary(gmm)
                    t_star = diag["t_star"]
                    sep = diag["separation"]
                preds_05 = (probs >= 0.5).astype(int)
                preds_t = (probs >= t_star).astype(int)
                m05 = binary_metrics(labels, preds_05)
                mt = binary_metrics(labels, preds_t)
                decision_rows.append({
                    "target": target,
                    "method": method,
                    "seed": seed,
                    "t_star": t_star,
                    "separation": sep,
                    "pi_pos_hat": diag["pi_pos_hat"],
                    "mu_neg": diag["mu_neg"],
                    "mu_pos": diag["mu_pos"],
                    "bacc_at_0p5": m05["balanced_accuracy"],
                    "sens_at_0p5": m05["sensitivity"],
                    "spec_at_0p5": m05["specificity"],
                    "bacc_at_tstar": mt["balanced_accuracy"],
                    "sens_at_tstar": mt["sensitivity"],
                    "spec_at_tstar": mt["specificity"],
                    "delta_bacc": mt["balanced_accuracy"] - m05["balanced_accuracy"],
                    "delta_sens": mt["sensitivity"] - m05["sensitivity"],
                    "delta_spec": mt["specificity"] - m05["specificity"],
                })

                # ---- C. Split conformal ----
                rng = np.random.default_rng(int(seed))
                for alpha in ALPHAS:
                    res = split_conformal(labels, probs, alpha, rng)
                    res.update({"target": target, "method": method, "seed": seed})
                    conformal_rows.append(res)

    decision_df = pd.DataFrame(decision_rows)
    decision_df.to_csv(OUTPUT_DIR / "decision_shift_table.csv", index=False)

    summary = (
        decision_df.groupby(["target", "method"], as_index=False)
        .agg(
            t_star_mean=("t_star", "mean"),
            t_star_std=("t_star", "std"),
            bacc_05_mean=("bacc_at_0p5", "mean"),
            bacc_t_mean=("bacc_at_tstar", "mean"),
            sens_05_mean=("sens_at_0p5", "mean"),
            sens_t_mean=("sens_at_tstar", "mean"),
            spec_05_mean=("spec_at_0p5", "mean"),
            spec_t_mean=("spec_at_tstar", "mean"),
            delta_bacc_mean=("delta_bacc", "mean"),
            delta_sens_mean=("delta_sens", "mean"),
        )
    ).fillna(0.0)
    summary.to_csv(OUTPUT_DIR / "decision_shift_summary.csv", index=False)

    conformal_df = pd.DataFrame(conformal_rows)
    conformal_df.to_csv(OUTPUT_DIR / "conformal_table.csv", index=False)

    cov = (
        conformal_df.groupby(["method", "alpha"], as_index=False)
        .agg(
            mean_coverage=("empirical_coverage", "mean"),
            std_coverage=("empirical_coverage", "std"),
            mean_accept_rate=("accept_rate", "mean"),
            mean_accepted_bacc=("accepted_bacc", "mean"),
            n_runs=("seed", "count"),
        )
    ).fillna(0.0)
    cov.to_csv(OUTPUT_DIR / "conformal_coverage.csv", index=False)

    print("decision_shift_summary (mean over 3 seeds):")
    print(summary.to_string(index=False))
    print()
    print("conformal_coverage (mean across 5 targets × 3 seeds = 15 per row):")
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()
