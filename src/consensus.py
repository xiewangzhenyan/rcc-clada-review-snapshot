"""Calibrated multi-seed consensus utilities for CLADA deployment.

该模块只处理多个已训练 CLADA checkpoint 的输出概率，不参与反向传播。
设计目标是把“多随机种子模型共识”从临时实验脚本中抽出来，形成论文中
可解释、可复现、可单元测试的 CMC-CLADA 部署模块。
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


REQUIRED_PREDICTION_COLUMNS = {"sample_id", "label", "probability"}


def _require_non_empty_probability_columns(probability_columns: Sequence[str]) -> list[str]:
    """校验 seed 概率列列表，避免无 seed 时生成没有意义的共识结果。"""

    columns = [str(column) for column in probability_columns]
    if not columns:
        raise ValueError("at least one probability column is required")
    if len(set(columns)) != len(columns):
        raise ValueError("probability column names must be unique")
    return columns


def _validate_probability_values(frame: pd.DataFrame, probability_columns: Sequence[str]) -> None:
    """确保每个 seed 输出都是合法二分类概率。

    CMC 的核心假设是概率级融合；如果输入含 NaN 或越界值，后续置信度、
    分歧度和 BACC 都会变得不可解释，因此在入口处直接报错。
    """

    missing_columns = [column for column in probability_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"missing probability columns: {missing_columns}")

    probabilities = frame.loc[:, list(probability_columns)].astype(float)
    if probabilities.isna().any().any():
        raise ValueError("probability columns must not contain NaN values")

    if ((probabilities < 0.0) | (probabilities > 1.0)).any().any():
        raise ValueError("probability columns must stay in [0, 1]")


def merge_seed_prediction_frames(
    prediction_frames: Sequence[pd.DataFrame],
    seed_names: Sequence[str],
) -> pd.DataFrame:
    """把多个 seed 的长表预测合并成按 sample_id 对齐的宽表。

    每个输入 frame 必须包含 sample_id、label、probability 三列。函数会：
    1. 检查每个 seed 覆盖的样本集合完全一致；
    2. 检查同一 sample_id 在不同 seed 下的 label 完全一致；
    3. 输出 sample_id、label 和每个 seed 的 probability 列。

    这样可以防止某个 checkpoint 使用了不同 split 或 manifest 时被静默融合。
    """

    names = _require_non_empty_probability_columns(seed_names)
    if len(prediction_frames) != len(names):
        raise ValueError("prediction_frames and seed_names must have the same length")

    prepared_frames: list[pd.DataFrame] = []
    for index, (frame, seed_name) in enumerate(zip(prediction_frames, names)):
        missing_columns = REQUIRED_PREDICTION_COLUMNS.difference(frame.columns)
        if missing_columns:
            raise ValueError(f"seed {seed_name} is missing columns: {sorted(missing_columns)}")

        prepared = frame.loc[:, ["sample_id", "label", "probability"]].copy()
        if prepared["sample_id"].duplicated().any():
            duplicated = prepared.loc[prepared["sample_id"].duplicated(), "sample_id"].tolist()
            raise ValueError(f"seed {seed_name} contains duplicated sample_id values: {duplicated}")

        prepared = prepared.rename(columns={"probability": seed_name})
        _validate_probability_values(prepared, [seed_name])
        prepared = prepared.sort_values("sample_id").reset_index(drop=True)
        prepared_frames.append(prepared)

        if index == 0:
            continue

        first_ids = set(prepared_frames[0]["sample_id"])
        current_ids = set(prepared["sample_id"])
        if first_ids != current_ids:
            missing_from_current = sorted(first_ids.difference(current_ids))
            extra_in_current = sorted(current_ids.difference(first_ids))
            raise ValueError(
                "sample_id mismatch across seed predictions: "
                f"missing_from_current={missing_from_current}, extra_in_current={extra_in_current}"
            )

    merged = prepared_frames[0]
    for prepared, seed_name in zip(prepared_frames[1:], names[1:]):
        merged = merged.merge(
            prepared,
            on="sample_id",
            how="inner",
            suffixes=("", f"_{seed_name}"),
        )
        label_column = f"label_{seed_name}"
        if not (merged["label"] == merged[label_column]).all():
            mismatched = merged.loc[merged["label"] != merged[label_column], "sample_id"].tolist()
            raise ValueError(f"label mismatch across seed predictions for sample_id values: {mismatched}")
        merged = merged.drop(columns=[label_column])

    return merged.loc[:, ["sample_id", "label", *names]].sort_values("sample_id").reset_index(drop=True)


def aggregate_seed_probabilities(
    frame: pd.DataFrame,
    probability_columns: Sequence[str],
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """计算 CMC-CLADA 概率共识与部署可靠性诊断字段。

    输出字段含义：
    - probability：多个 seed 阳性概率的简单平均，是最终 fixed-threshold 评估输入；
    - prediction：基于 threshold 的二分类预测；
    - confidence：远离 0.5 的程度，表示最终预测置信度；
    - seed_probability_std：不同 seed 概率的标准差，表示 epistemic uncertainty；
    - positive_vote_fraction：预测为阳性的 seed 占比；
    - vote_disagreement：少数票占比，越高说明 seed 决策越不一致。
    """

    columns = _require_non_empty_probability_columns(probability_columns)
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must stay in [0, 1]")
    _validate_probability_values(frame, columns)

    output = frame.copy()
    seed_probabilities = output.loc[:, columns].astype(float)
    positive_votes = seed_probabilities.ge(threshold)
    positive_vote_fraction = positive_votes.mean(axis=1)

    output["probability"] = seed_probabilities.mean(axis=1)
    output["prediction"] = output["probability"].ge(threshold).astype(int)
    output["confidence"] = output["probability"].map(lambda value: max(float(value), 1.0 - float(value)))
    output["seed_probability_std"] = seed_probabilities.std(axis=1, ddof=0)
    output["positive_vote_fraction"] = positive_vote_fraction
    output["vote_disagreement"] = positive_vote_fraction.map(lambda value: min(float(value), 1.0 - float(value)))
    return output


def summarize_consensus_diagnostics(
    consensus_frame: pd.DataFrame,
    *,
    high_disagreement_threshold: float = 1.0 / 3.0,
) -> dict[str, float]:
    """汇总 CMC 可靠性诊断，便于写入 metrics.json 和论文补充表。

    对三 seed 设置而言，vote_disagreement >= 1/3 表示至少一个 seed 与多数票相反。
    这个指标不依赖 patient-external 标签，因此可以作为部署阶段的可解释风险信号。
    """

    required_columns = {"confidence", "seed_probability_std", "vote_disagreement"}
    missing_columns = required_columns.difference(consensus_frame.columns)
    if missing_columns:
        raise ValueError(f"consensus frame is missing columns: {sorted(missing_columns)}")

    if consensus_frame.empty:
        return {
            "mean_confidence": float("nan"),
            "mean_seed_probability_std": float("nan"),
            "mean_vote_disagreement": float("nan"),
            "high_disagreement_fraction": float("nan"),
        }

    high_disagreement = consensus_frame["vote_disagreement"].ge(high_disagreement_threshold)
    return {
        "mean_confidence": float(consensus_frame["confidence"].mean()),
        "mean_seed_probability_std": float(consensus_frame["seed_probability_std"].mean()),
        "mean_vote_disagreement": float(consensus_frame["vote_disagreement"].mean()),
        "high_disagreement_fraction": float(high_disagreement.mean()),
    }


def select_candidate_by_validation_metrics(
    candidates: Sequence[dict],
    *,
    primary_metric: str = "balanced_accuracy",
    tie_breakers: Sequence[str] = ("auc", "mcc", "f1"),
    name_key: str = "run_name",
) -> dict:
    """根据开发/校准集指标选择部署候选。

    该函数用于 target-development gated seed selection：只读取 target_test
    或其他预先指定开发集上的指标，选择一个 seed checkpoint 部署到
    patient_external。patient_external 标签不会参与排序，因此比直接挑外测
    最优 seed 更符合论文复现逻辑。

    排序规则：
    1. primary_metric 越大越好，默认 BACC；
    2. tie_breakers 依次越大越好，默认 AUC、MCC、F1；
    3. 如果所有指标仍完全相同，按 run_name 字符串升序，保证结果稳定。
    """

    if not candidates:
        raise ValueError("at least one candidate metric row is required")

    validated = []
    for candidate in candidates:
        if name_key not in candidate:
            raise ValueError(f"candidate is missing name key: {name_key}")
        if primary_metric not in candidate:
            raise ValueError(f"candidate is missing primary metric: {primary_metric}")

        row = dict(candidate)
        row["selection_metric"] = primary_metric
        row["selection_metric_value"] = float(candidate[primary_metric])
        validated.append(row)

    metric_order = [primary_metric, *tie_breakers]

    def sort_key(candidate: dict):
        metric_values = []
        for metric_name in metric_order:
            raw_value = candidate.get(metric_name, float("-inf"))
            if raw_value is None:
                raw_value = float("-inf")
            metric_values.append(-float(raw_value))
        return (*metric_values, str(candidate[name_key]))

    return dict(sorted(validated, key=sort_key)[0])
