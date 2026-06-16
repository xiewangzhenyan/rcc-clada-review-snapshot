"""Evaluate generic multi-seed consensus baselines from saved prediction CSVs.

这个脚本用于回答审稿人最可能追问的问题：
RCC-CLADA 的收益是不是只是“任意方法做 ensemble 都会有”的普通现象？

脚本不重新训练，也不重新跑 checkpoint 推理，而是复用已有 formal run 目录下
的 `predictions.csv`。这样可以快速构建 CDAN / source-only 等方法的 3-seed
probability consensus 对照，并与 RCC-CLADA 的部署可靠性结果放在同一口径下比较。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spyderman.evaluation.metrics import compute_binary_metrics, compute_rejection_aware_metrics  # noqa: E402
from spyderman.evaluation.reliability import (  # noqa: E402
    compute_confidence_gated_metrics,
    summarize_error_instability,
    summarize_risk_coverage_auc,
)
from spyderman.methods.consensus import (  # noqa: E402
    aggregate_seed_probabilities,
    merge_seed_prediction_frames,
    summarize_consensus_diagnostics,
)


TARGETS = ["covid", "hbv", "hcv", "hiv", "zika"]
DEFAULT_BATCH_ROOT = REPO_ROOT / "experiments" / "batch_runs" / "q2_last_round"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "experiments" / "batch_runs" / "consensus_ablation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", default=TARGETS)
    parser.add_argument("--method", default="cdan")
    parser.add_argument("--backbone", default="mobilenet_v3_large")
    parser.add_argument("--batch-root", default=str(DEFAULT_BATCH_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT / "cdan"))
    parser.add_argument("--seeds", nargs="+", default=["20260417", "20260418", "20260419"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--confidence-thresholds", nargs="+", type=float, default=[0.90])
    parser.add_argument("--coverage-grid", nargs="+", type=float, default=[0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    return parser.parse_args()


def _safe_float(value):
    """把 numpy / NaN 转成 JSON 可序列化的 Python float。"""

    try:
        value = float(value)
    except Exception:
        return value
    if math.isnan(value):
        return float("nan")
    return value


def _json_ready(payload):
    """递归清理 numpy 标量，避免 json.dump 在实验落盘时失败。"""

    if isinstance(payload, dict):
        return {key: _json_ready(value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_json_ready(value) for value in payload]
    if isinstance(payload, tuple):
        return [_json_ready(value) for value in payload]
    if isinstance(payload, (np.integer,)):
        return int(payload)
    if isinstance(payload, (np.floating,)):
        return _safe_float(payload)
    return payload


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_ready(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _directory_method_name(method: str) -> str:
    """把 method 名转换成 batch_runs 目录中的 stem。

    目前主实验目录使用 `source_only`，其余方法通常直接使用 method 名。
    单独抽出来是为了后续扩展 DANN/source-only consensus 时不改核心逻辑。
    """

    return str(method)


def _target_run_dirs(batch_root: Path, target: str, method: str, backbone: str, seeds: list[str]) -> list[Path]:
    """定位一个 target/method 的 formal seed run 目录。"""

    method_dir = _directory_method_name(method)
    run_root = batch_root / f"{target}_mobilenet_{method_dir}" / "runs"
    run_dirs: list[Path] = []
    for seed in seeds:
        pattern = f"{target}_{backbone}_{method}_seed{seed}_formal"
        matches = sorted(run_root.glob(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected exactly one formal run for target={target}, method={method}, "
                f"seed={seed}, pattern={run_root / pattern}, found={len(matches)}"
            )
        run_dirs.append(matches[0])
    return run_dirs


def _read_prediction_frame(path: Path) -> pd.DataFrame:
    """读取并校验单个 seed 的 prediction CSV。"""

    frame = pd.read_csv(path)
    required = {"sample_id", "label", "probability"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"prediction file {path} missing columns: {sorted(missing)}")
    # 只保留共识需要的三列，防止历史 CSV 中额外字段影响后续 merge。
    return frame.loc[:, ["sample_id", "label", "probability"]].copy()


def _single_seed_metric_rows(
    prediction_frames: list[pd.DataFrame],
    seed_names: list[str],
    *,
    target: str,
    method: str,
    threshold: float,
) -> list[dict]:
    """基于完整 patient-external 预测重新计算单 seed fixed-threshold 指标。"""

    rows: list[dict] = []
    for seed_name, frame in zip(seed_names, prediction_frames):
        metrics = compute_binary_metrics(frame["label"].tolist(), frame["probability"].tolist(), threshold=threshold)
        rows.append(
            {
                "target": target,
                "method": method,
                "seed": seed_name,
                "balanced_accuracy": float(metrics["balanced_accuracy"]),
                "sensitivity": float(metrics["sensitivity"]),
                "specificity": float(metrics["specificity"]),
                "auc": _safe_float(metrics["auc"]),
                "mcc": _safe_float(metrics["mcc"]),
                "tp": int(metrics["tp"]),
                "tn": int(metrics["tn"]),
                "fp": int(metrics["fp"]),
                "fn": int(metrics["fn"]),
            }
        )
    return rows


def _policy_row(target: str, method: str, policy: str, metrics: dict, *, extra: dict | None = None) -> dict:
    """统一整理 full / selective policy 指标行。"""

    row = {
        "target": target,
        "method": method,
        "policy": policy,
        "balanced_accuracy": _safe_float(metrics.get("balanced_accuracy", float("nan"))),
        "sensitivity": _safe_float(metrics.get("sensitivity", float("nan"))),
        "specificity": _safe_float(metrics.get("specificity", float("nan"))),
        "auc": _safe_float(metrics.get("auc", float("nan"))),
        "mcc": _safe_float(metrics.get("mcc", float("nan"))),
        "acceptance_rate": _safe_float(metrics.get("acceptance_rate", 1.0)),
        "accepted_count": int(metrics.get("accepted_count", metrics.get("total_count", 0))),
        "rejected_count": int(metrics.get("rejected_count", 0)),
        "total_count": int(metrics.get("total_count", metrics.get("accepted_count", 0))),
        "tp": int(metrics.get("tp", 0)),
        "tn": int(metrics.get("tn", 0)),
        "fp": int(metrics.get("fp", 0)),
        "fn": int(metrics.get("fn", 0)),
    }
    if extra:
        row.update(extra)
    row["errors"] = int(row["fp"] + row["fn"])
    return row


def _unanimous_vote_metrics(consensus: pd.DataFrame, *, threshold: float) -> dict:
    """只自动接受 seed 投票完全一致的样本。"""

    rejected = consensus["vote_disagreement"].gt(0.0).tolist()
    metrics = compute_rejection_aware_metrics(
        consensus["label"].tolist(),
        consensus["probability"].tolist(),
        threshold=threshold,
        rejected_mask=rejected,
    )
    metrics["policy"] = "unanimous_vote"
    return metrics


def _risk_coverage_rows(
    consensus: pd.DataFrame,
    *,
    target: str,
    method: str,
    threshold: float,
    coverage_grid: list[float],
) -> list[dict]:
    """按 consensus confidence 构建 risk-coverage 曲线。

    coverage=0.8 表示只自动接受置信度最高的 80% 样本；剩余样本视为人工复核。
    这个曲线用于比较“普通 CDAN consensus”与 RCC-CLADA 的选择性部署能力。
    """

    rows: list[dict] = []
    total = len(consensus)
    ordered = consensus.sort_values(["confidence", "sample_id"], ascending=[False, True]).reset_index(drop=True)
    for coverage in sorted(float(value) for value in coverage_grid):
        if not 0.0 < coverage <= 1.0:
            raise ValueError("coverage values must stay in (0, 1]")
        accepted_count = max(1, int(math.ceil(total * coverage)))
        accepted_ids = set(ordered.iloc[:accepted_count]["sample_id"])
        rejected_mask = [sample_id not in accepted_ids for sample_id in consensus["sample_id"]]
        metrics = compute_rejection_aware_metrics(
            consensus["label"].tolist(),
            consensus["probability"].tolist(),
            threshold=threshold,
            rejected_mask=rejected_mask,
        )
        rows.append(
            {
                "target": target,
                "method": method,
                "coverage": float(metrics["acceptance_rate"]),
                "requested_coverage": coverage,
                "retained_balanced_accuracy": _safe_float(metrics["balanced_accuracy"]),
                "risk": _safe_float(1.0 - float(metrics["balanced_accuracy"])),
                "accepted_count": int(metrics["accepted_count"]),
                "total_count": int(metrics["total_count"]),
                "errors": int(metrics["fp"] + metrics["fn"]),
            }
        )
    return rows


def _summarize_policy_rows(policy_rows: list[dict]) -> pd.DataFrame:
    """按 policy 汇总五个 target 的均值和总错误数。"""

    frame = pd.DataFrame(policy_rows)
    rows: list[dict] = []
    for (method, policy), group in frame.groupby(["method", "policy"], dropna=False):
        valid = group["balanced_accuracy"].notna()
        rows.append(
            {
                "method": method,
                "policy": policy,
                "mean_balanced_accuracy": float(group.loc[valid, "balanced_accuracy"].mean()),
                "mean_acceptance_rate": float(group["acceptance_rate"].mean()),
                "valid_target_count": int(valid.sum()),
                "target_count": int(len(group)),
                "total_accepted": int(group["accepted_count"].sum()),
                "total_rejected": int(group["rejected_count"].sum()),
                "total_count": int(group["total_count"].sum()),
                "total_errors": int(group["errors"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(["method", "mean_balanced_accuracy"], ascending=[True, False])


def _summarize_risk_curve(risk_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成 mean risk-coverage 曲线和 normalized AURC 汇总。"""

    per_target = pd.DataFrame(risk_rows)
    summary = (
        per_target.groupby(["method", "requested_coverage"], as_index=False)
        .agg(
            coverage=("coverage", "mean"),
            retained_balanced_accuracy=("retained_balanced_accuracy", "mean"),
            total_errors=("errors", "sum"),
        )
        .sort_values(["method", "coverage"])
    )
    summary["risk"] = 1.0 - summary["retained_balanced_accuracy"].astype(float)
    aurc = summarize_risk_coverage_auc(summary.loc[:, ["method", "coverage", "retained_balanced_accuracy", "risk"]])
    return summary, aurc


def evaluate_target(
    *,
    target: str,
    method: str,
    backbone: str,
    batch_root: Path,
    output_root: Path,
    seeds: list[str],
    threshold: float,
    confidence_thresholds: list[float],
    coverage_grid: list[float],
) -> dict:
    """评估单个 target 的 method consensus，并写出 per-target artifacts。"""

    run_dirs = _target_run_dirs(batch_root, target, method, backbone, seeds)
    seed_names = [run_dir.name for run_dir in run_dirs]
    prediction_paths = [run_dir / "predictions.csv" for run_dir in run_dirs]
    prediction_frames = [_read_prediction_frame(path) for path in prediction_paths]

    merged = merge_seed_prediction_frames(prediction_frames, seed_names)
    consensus = aggregate_seed_probabilities(merged, seed_names, threshold=threshold)
    consensus["correct"] = consensus["prediction"].astype(int).eq(consensus["label"].astype(int))

    full_metrics = compute_binary_metrics(consensus["label"].tolist(), consensus["probability"].tolist(), threshold=threshold)
    diagnostics = summarize_consensus_diagnostics(consensus)
    single_seed_rows = _single_seed_metric_rows(
        prediction_frames,
        seed_names,
        target=target,
        method=method,
        threshold=threshold,
    )
    single_seed_mean = float(pd.DataFrame(single_seed_rows)["balanced_accuracy"].mean())

    policy_rows = [
        _policy_row(
            target,
            f"{method}_consensus",
            f"{method}_consensus_full",
            {
                **full_metrics,
                "acceptance_rate": 1.0,
                "accepted_count": len(consensus),
                "rejected_count": 0,
                "total_count": len(consensus),
            },
            extra={"threshold_strategy": "full_fixed"},
        )
    ]

    unanimous_metrics = _unanimous_vote_metrics(consensus, threshold=threshold)
    policy_rows.append(
        _policy_row(
            target,
            f"{method}_consensus",
            f"{method}_consensus_unanimous_vote",
            unanimous_metrics,
            extra={"threshold_strategy": "vote_disagreement_eq_0"},
        )
    )

    for confidence_threshold in confidence_thresholds:
        metrics = compute_confidence_gated_metrics(
            consensus["label"].tolist(),
            consensus["probability"].tolist(),
            confidence_threshold=confidence_threshold,
            policy_name=f"{method}_consensus_confidence_{int(confidence_threshold * 100)}",
        )
        policy_rows.append(
            _policy_row(
                target,
                f"{method}_consensus",
                f"{method}_consensus_confidence_{int(confidence_threshold * 100)}",
                metrics,
                extra={
                    "threshold_strategy": "static_consensus_confidence",
                    "confidence_threshold": float(confidence_threshold),
                },
            )
        )

    risk_rows = _risk_coverage_rows(
        consensus,
        target=target,
        method=f"{method}_consensus",
        threshold=threshold,
        coverage_grid=coverage_grid,
    )
    instability_summary = summarize_error_instability(
        consensus,
        metric_columns=["seed_probability_std", "vote_disagreement"],
    )

    target_output = output_root / target
    target_output.mkdir(parents=True, exist_ok=True)
    consensus.to_csv(target_output / "consensus_predictions.csv", index=False)
    pd.DataFrame(single_seed_rows).to_csv(target_output / "single_seed_metrics.csv", index=False)
    pd.DataFrame(policy_rows).to_csv(target_output / "policy_metrics.csv", index=False)
    pd.DataFrame(risk_rows).to_csv(target_output / "risk_coverage.csv", index=False)
    instability_summary.to_csv(target_output / "error_instability_summary.csv", index=False)

    payload = {
        "target": target,
        "method": method,
        "backbone": backbone,
        "seeds": seeds,
        "source_run_dirs": seed_names,
        "source_prediction_paths": [str(path) for path in prediction_paths],
        "full_metrics": full_metrics,
        "single_seed_mean_bacc": single_seed_mean,
        "delta_vs_single_seed_mean_bacc": float(full_metrics["balanced_accuracy"] - single_seed_mean),
        "diagnostics": diagnostics,
        "policy_rows": policy_rows,
        "risk_rows": risk_rows,
        "error_instability_summary": instability_summary.to_dict("records"),
    }
    _write_json(target_output / "metrics.json", payload)
    return payload


def _write_summary_markdown(
    path: Path,
    *,
    method: str,
    policy_summary: pd.DataFrame,
    aurc_summary: pd.DataFrame,
    target_payloads: list[dict],
) -> None:
    """写出可直接粘到补充材料的 Markdown 摘要。"""

    target_rows = []
    for payload in target_payloads:
        full = payload["full_metrics"]
        target_rows.append(
            {
                "Target": payload["target"].upper(),
                "Consensus BACC": f"{float(full['balanced_accuracy']):.4f}",
                "Single-seed mean": f"{float(payload['single_seed_mean_bacc']):.4f}",
                "Delta": f"{float(payload['delta_vs_single_seed_mean_bacc']):+.4f}",
            }
        )
    target_frame = pd.DataFrame(target_rows)

    lines = [
        f"# {method.upper()} consensus ablation",
        "",
        "该结果用于检验 RCC-CLADA 是否只是普通 multi-seed consensus 的收益。",
        "",
        "## Per-target full-coverage consensus",
        "",
        target_frame.to_markdown(index=False),
        "",
        "## Policy summary",
        "",
        policy_summary.to_markdown(index=False),
        "",
        "## Risk-coverage AURC",
        "",
        aurc_summary.to_markdown(index=False),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    batch_root = Path(args.batch_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    target_payloads: list[dict] = []
    all_policy_rows: list[dict] = []
    all_risk_rows: list[dict] = []
    for target in args.targets:
        payload = evaluate_target(
            target=target,
            method=args.method,
            backbone=args.backbone,
            batch_root=batch_root,
            output_root=output_root,
            seeds=[str(seed) for seed in args.seeds],
            threshold=float(args.threshold),
            confidence_thresholds=[float(value) for value in args.confidence_thresholds],
            coverage_grid=[float(value) for value in args.coverage_grid],
        )
        target_payloads.append(payload)
        all_policy_rows.extend(payload["policy_rows"])
        all_risk_rows.extend(payload["risk_rows"])
        print(
            f"{target}: {args.method}_consensus BACC={payload['full_metrics']['balanced_accuracy']:.4f} "
            f"single_mean={payload['single_seed_mean_bacc']:.4f} "
            f"delta={payload['delta_vs_single_seed_mean_bacc']:+.4f}"
        )

    all_policy = pd.DataFrame(all_policy_rows)
    policy_summary = _summarize_policy_rows(all_policy_rows)
    risk_per_target = pd.DataFrame(all_risk_rows)
    risk_summary, aurc_summary = _summarize_risk_curve(all_risk_rows)

    all_policy.to_csv(output_root / "all_policy_metrics.csv", index=False)
    policy_summary.to_csv(output_root / "policy_summary.csv", index=False)
    risk_per_target.to_csv(output_root / "risk_coverage_per_target.csv", index=False)
    risk_summary.to_csv(output_root / "risk_coverage_summary.csv", index=False)
    aurc_summary.to_csv(output_root / "aurc_summary.csv", index=False)

    full_policy = policy_summary.loc[policy_summary["policy"].eq(f"{args.method}_consensus_full")].iloc[0]
    summary_payload = {
        "method": f"{args.method}_consensus",
        "backbone": args.backbone,
        "batch_root": str(batch_root),
        "output_root": str(output_root),
        "seeds": args.seeds,
        "targets": target_payloads,
        "mean_full_coverage_bacc": float(full_policy["mean_balanced_accuracy"]),
        "mean_full_coverage_delta_vs_single_seed": float(
            np.mean([payload["delta_vs_single_seed_mean_bacc"] for payload in target_payloads])
        ),
        "policy_summary": policy_summary.to_dict("records"),
        "aurc_summary": aurc_summary.to_dict("records"),
    }
    _write_json(output_root / "summary.json", summary_payload)
    _write_summary_markdown(
        output_root / "summary.md",
        method=args.method,
        policy_summary=policy_summary,
        aurc_summary=aurc_summary,
        target_payloads=target_payloads,
    )

    print(f"mean_full_coverage_bacc={summary_payload['mean_full_coverage_bacc']:.4f}")
    print(
        "mean_delta_vs_single_seed="
        f"{summary_payload['mean_full_coverage_delta_vs_single_seed']:+.4f}"
    )
    print(f"summary={output_root / 'summary.json'}")


if __name__ == "__main__":
    main()

