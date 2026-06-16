from __future__ import annotations

"""部署可靠性评估工具。

本模块只处理已经产生的预测概率，不参与模型训练。它的目标是把
confidence-gated selective prediction 的公共逻辑从实验脚本里抽出来，
方便单元测试、复现实验和论文表格生成共用同一套口径。
"""

import numpy as np
import pandas as pd

from spyderman.evaluation.metrics import compute_binary_metrics, compute_rejection_aware_metrics


def confidence_rejected_mask(probabilities, *, confidence_threshold: float) -> list[bool]:
    """根据 ``max(p, 1-p)`` 生成拒判掩码。

    Parameters
    ----------
    probabilities : sequence of float
        二分类正类概率。
    confidence_threshold : float
        部署置信度阈值；低于该阈值的样本进入人工复核，不自动输出诊断。

    Returns
    -------
    list[bool]
        True 表示该样本被拒判，False 表示该样本被自动接受。
    """

    probs = np.asarray(probabilities, dtype=float)
    if ((probs < 0.0) | (probs > 1.0)).any():
        raise ValueError("probabilities must stay in [0, 1]")
    if not 0.0 <= float(confidence_threshold) <= 1.0:
        raise ValueError("confidence_threshold must stay in [0, 1]")

    # 置信度定义为距离 0.5 决策边界的程度；越接近 0.5，越应该交给人工复核。
    confidences = np.maximum(probs, 1.0 - probs)
    return (confidences < confidence_threshold).tolist()


def compute_confidence_gated_metrics(
    labels,
    probabilities,
    *,
    confidence_threshold: float | None,
    policy_name: str,
    class_threshold: float = 0.5,
) -> dict:
    """计算 full-coverage 或 confidence-gated 评估指标。

    ``confidence_threshold=None`` 时返回完整样本 fixed-threshold 指标；
    否则先按置信度阈值拒判，再在保留样本上计算 BACC、sensitivity、
    specificity 等指标。所有输出都带上 policy 和阈值字段，便于直接
    合并成论文表格。
    """

    labels = list(labels)
    probabilities = list(probabilities)

    if confidence_threshold is None:
        metrics = compute_binary_metrics(labels, probabilities, threshold=class_threshold)
        metrics.update(
            {
                "policy": policy_name,
                "confidence_threshold": float("nan"),
                "acceptance_rate": 1.0,
                "total_count": len(labels),
                "accepted_count": len(labels),
                "rejected_count": 0,
            }
        )
        return metrics

    rejected_mask = confidence_rejected_mask(
        probabilities,
        confidence_threshold=float(confidence_threshold),
    )
    metrics = compute_rejection_aware_metrics(
        labels,
        probabilities,
        threshold=class_threshold,
        rejected_mask=rejected_mask,
    )
    metrics.update(
        {
            "policy": policy_name,
            "confidence_threshold": float(confidence_threshold),
        }
    )
    return metrics


def build_comparative_risk_coverage_table(
    baseline_rows,
    cmc_rows,
    *,
    cmc_method_name: str = "rcc_clada",
) -> pd.DataFrame:
    """把原方法 risk-coverage 曲线与 RCC/CMC 曲线合并成统一长表。

    Parameters
    ----------
    baseline_rows : iterable or DataFrame
        原 source_only / DANN / CDAN / CLADA 的 risk-coverage 结果，至少包含
        ``method``、``coverage``、``retained_balanced_accuracy`` 三列。
    cmc_rows : iterable or DataFrame
        RCC/CMC 曲线，至少包含 ``coverage`` 和 ``mean_retained_bacc`` 两列。
    cmc_method_name : str
        合并后给 RCC/CMC 曲线使用的方法名。

    Returns
    -------
    DataFrame
        统一列为 ``method``、``coverage``、``retained_balanced_accuracy``、
        ``risk``，其中 ``risk = 1 - retained_balanced_accuracy``。
    """

    baseline = pd.DataFrame(baseline_rows).copy()
    cmc = pd.DataFrame(cmc_rows).copy()
    required_baseline = {"method", "coverage", "retained_balanced_accuracy"}
    required_cmc = {"coverage", "mean_retained_bacc"}
    missing_baseline = required_baseline.difference(baseline.columns)
    missing_cmc = required_cmc.difference(cmc.columns)
    if missing_baseline:
        raise ValueError(f"baseline rows missing columns: {sorted(missing_baseline)}")
    if missing_cmc:
        raise ValueError(f"cmc rows missing columns: {sorted(missing_cmc)}")

    baseline = baseline.loc[:, ["method", "coverage", "retained_balanced_accuracy"]]
    cmc = cmc.loc[:, ["coverage", "mean_retained_bacc"]].rename(
        columns={"mean_retained_bacc": "retained_balanced_accuracy"}
    )
    cmc.insert(0, "method", str(cmc_method_name))

    combined = pd.concat([baseline, cmc], ignore_index=True)
    combined["coverage"] = combined["coverage"].astype(float)
    combined["retained_balanced_accuracy"] = combined["retained_balanced_accuracy"].astype(float)
    combined["risk"] = 1.0 - combined["retained_balanced_accuracy"]
    return combined.sort_values(["method", "coverage"]).reset_index(drop=True)


def summarize_risk_coverage_auc(risk_coverage_table: pd.DataFrame) -> pd.DataFrame:
    """按方法汇总 risk-coverage 曲线面积和均值风险。

    若每个方法只有一个 coverage 点，面积退化为该点 risk，方便小单测覆盖。
    正式图表中 coverage 网格为 0.50 到 1.00，AURC 使用 trapezoid 积分。
    """

    table = pd.DataFrame(risk_coverage_table).copy()
    required = {"method", "coverage", "risk"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"risk coverage table missing columns: {sorted(missing)}")

    rows = []
    for method, group in table.groupby("method"):
        ordered = group.sort_values("coverage")
        coverage = ordered["coverage"].to_numpy(float)
        risk = ordered["risk"].to_numpy(float)
        if len(ordered) == 1:
            aurc = float(risk[0])
        else:
            aurc = float(np.trapz(risk, coverage) / (coverage.max() - coverage.min()))
        rows.append(
            {
                "method": method,
                "mean_risk": float(risk.mean()),
                "normalized_aurc": aurc,
                "mean_retained_bacc": float(ordered["retained_balanced_accuracy"].mean()),
                "full_coverage_bacc": float(ordered.loc[ordered["coverage"].idxmax(), "retained_balanced_accuracy"]),
            }
        )
    return pd.DataFrame(rows).sort_values("normalized_aurc").reset_index(drop=True)


def summarize_error_instability(rows, *, metric_columns: list[str]) -> pd.DataFrame:
    """比较正确样本与错误样本的 seed-instability 指标差异。

    该函数服务于 RCC-CLADA 的诊断图和补充表：如果错误样本的
    ``seed_probability_std`` 或 ``vote_disagreement`` 明显高于正确样本，
    就能支持“seed-level instability identifies deployment risk”的论文论点。
    """

    frame = pd.DataFrame(rows).copy()
    if "correct" not in frame.columns:
        raise ValueError("rows must contain a boolean 'correct' column")
    missing_metrics = [column for column in metric_columns if column not in frame.columns]
    if missing_metrics:
        raise ValueError(f"rows missing metric columns: {missing_metrics}")

    correct = frame.loc[frame["correct"].astype(bool)]
    error = frame.loc[~frame["correct"].astype(bool)]
    summaries = []
    for metric in metric_columns:
        correct_values = correct[metric].astype(float).to_numpy()
        error_values = error[metric].astype(float).to_numpy()
        correct_mean = float(correct_values.mean()) if len(correct_values) else float("nan")
        error_mean = float(error_values.mean()) if len(error_values) else float("nan")
        correct_std = float(correct_values.std(ddof=1)) if len(correct_values) > 1 else 0.0
        error_std = float(error_values.std(ddof=1)) if len(error_values) > 1 else 0.0
        pooled_denom = max(len(correct_values) + len(error_values) - 2, 1)
        pooled_var = (
            ((len(correct_values) - 1) * (correct_std**2) + (len(error_values) - 1) * (error_std**2))
            / pooled_denom
        )
        pooled_std = float(np.sqrt(max(pooled_var, 0.0)))
        mean_delta = error_mean - correct_mean
        cohens_d = float(mean_delta / pooled_std) if pooled_std > 0 else float("inf")
        ratio = float(error_mean / correct_mean) if correct_mean > 0 else float("inf")
        summaries.append(
            {
                "metric": metric,
                "n_correct": int(len(correct_values)),
                "n_error": int(len(error_values)),
                "correct_mean": correct_mean,
                "error_mean": error_mean,
                "correct_std": correct_std,
                "error_std": error_std,
                "mean_delta_error_minus_correct": float(mean_delta),
                "error_to_correct_mean_ratio": ratio,
                "cohens_d_error_vs_correct": cohens_d,
            }
        )
    return pd.DataFrame(summaries)
