from __future__ import annotations
"""Binary threshold selection utilities.

Provides supervised strategies (balanced-accuracy, sensitivity-constrained)
as well as CLADA unsupervised strategies (GMM bimodality, confidence
percentile) that work without target-domain labels.
"""

import numpy as np
from sklearn.mixture import GaussianMixture


def apply_threshold(probabilities, threshold):
    """Convert positive-class probabilities to 0/1 predictions."""

    return [1 if float(probability) >= float(threshold) else 0 for probability in probabilities]


def _balanced_accuracy(labels, predictions):
    """Compute binary balanced accuracy, handling edge cases."""

    positives = [index for index, label in enumerate(labels) if int(label) == 1]
    negatives = [index for index, label in enumerate(labels) if int(label) == 0]
    if not positives or not negatives:
        raise ValueError("balanced-accuracy threshold selection requires both positive and negative labels")

    sensitivity = sum(1 for index in positives if int(predictions[index]) == 1) / len(positives)
    specificity = sum(1 for index in negatives if int(predictions[index]) == 0) / len(negatives)
    return (sensitivity + specificity) / 2.0


def _sensitivity_specificity(labels, predictions):
    """Return sensitivity / specificity for threshold evaluation."""

    positives = [index for index, label in enumerate(labels) if int(label) == 1]
    negatives = [index for index, label in enumerate(labels) if int(label) == 0]
    if not positives or not negatives:
        raise ValueError("threshold selection requires both positive and negative labels")
    sensitivity = sum(1 for index in positives if int(predictions[index]) == 1) / len(positives)
    specificity = sum(1 for index in negatives if int(predictions[index]) == 0) / len(negatives)
    return sensitivity, specificity


def select_balanced_accuracy_threshold(labels, probabilities):
    """Select the smallest threshold that maximises balanced accuracy.

    When multiple thresholds tie, the smallest is preferred (higher recall).
    """

    labels = list(labels)
    probabilities = list(probabilities)
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have the same length")
    if not labels:
        raise ValueError("threshold selection requires at least one prediction")

    candidate_thresholds = sorted({float(probability) for probability in probabilities})
    best_threshold = candidate_thresholds[0]
    best_bacc = -1.0
    for threshold in candidate_thresholds:
        predictions = apply_threshold(probabilities, threshold)
        bacc = _balanced_accuracy(labels, predictions)
        if bacc > best_bacc:
            best_threshold = threshold
            best_bacc = bacc

    return {
        "threshold": best_threshold,
        "balanced_accuracy": best_bacc,
    }


def select_sensitivity_constrained_threshold(labels, probabilities, min_sensitivity=0.9):
    """Select the highest-specificity threshold satisfying a minimum sensitivity.

    For diagnostic tasks where missing a positive is more costly than a
    false positive.  When specificity ties, balanced accuracy breaks the tie.
    """

    labels = list(labels)
    probabilities = list(probabilities)
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have the same length")
    if not labels:
        raise ValueError("threshold selection requires at least one prediction")

    best = None
    for threshold in sorted({float(probability) for probability in probabilities}):
        predictions = apply_threshold(probabilities, threshold)
        sensitivity, specificity = _sensitivity_specificity(labels, predictions)
        if sensitivity < min_sensitivity:
            continue
        balanced_accuracy = (sensitivity + specificity) / 2.0
        candidate = {
            "threshold": threshold,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "balanced_accuracy": balanced_accuracy,
        }
        if best is None:
            best = candidate
            continue
        current_key = (candidate["specificity"], candidate["balanced_accuracy"], candidate["threshold"])
        best_key = (best["specificity"], best["balanced_accuracy"], best["threshold"])
        if current_key > best_key:
            best = candidate

    if best is None:
        raise ValueError(f"no threshold satisfies min_sensitivity={min_sensitivity}")
    return best


def _confidence(values):
    """Per-sample confidence: max(p, 1-p) for each probability."""
    return np.maximum(np.asarray(values, dtype=float), 1.0 - np.asarray(values, dtype=float))


def select_unsupervised_entropy_threshold(probabilities):
    """Unsupervised threshold via 2-component GMM on the probability distribution.

    Fits a two-component Gaussian Mixture to the unlabeled target-domain
    predictions and returns the Bayes decision boundary where the posterior
    probabilities of the two components are equal.

    When the GMM fails to separate two distinct components (means closer than
    0.05) the strategy falls back to a fixed 0.5 threshold.

    Returns
    -------
    dict
        Keys: *threshold*, *strategy* (``"entropy_bimodal"`` or
        ``"entropy_bimodal_fallback"``), *gmm_means*, *gmm_weights*.
    """
    probs = np.asarray(probabilities, dtype=float).reshape(-1, 1)
    if len(probs) < 4:
        return {"threshold": 0.5, "strategy": "entropy_bimodal_fallback"}

    try:
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(probs)
    except Exception:
        return {"threshold": 0.5, "strategy": "entropy_bimodal_fallback"}

    means = sorted(gmm.means_.ravel().tolist())
    if abs(means[1] - means[0]) < 0.05:
        return {
            "threshold": 0.5,
            "strategy": "entropy_bimodal_fallback",
            "gmm_means": means,
            "gmm_weights": gmm.weights_.tolist(),
        }

    candidates = np.linspace(max(0.01, means[0]), min(0.99, means[1]), 200)
    best_boundary = 0.5
    best_diff = float("inf")
    for t in candidates:
        t_arr = np.array([[t]])
        resp = gmm.predict_proba(t_arr)[0]
        diff = abs(resp[0] - resp[1])
        if diff < best_diff:
            best_diff = diff
            best_boundary = float(t)

    return {
        "threshold": best_boundary,
        "strategy": "entropy_bimodal",
        "gmm_means": means,
        "gmm_weights": gmm.weights_.tolist(),
    }


def select_unsupervised_confidence_gmm_threshold(probabilities, min_mean_gap=0.05):
    """在无标签目标域上用置信度双峰分布选择拒判阈值。

    该函数与 ``select_unsupervised_entropy_threshold`` 的关键区别是：
    这里先把正类概率 ``p`` 映射为部署置信度 ``max(p, 1-p)``，再拟合
    2 成分 GMM。这样得到的阈值与推理阶段的拒判变量完全一致，避免
    “在正类概率上校准、却在置信度上拒判”的语义错位。

    Parameters
    ----------
    probabilities : sequence of float
        模型输出的正类概率。
    min_mean_gap : float
        两个 GMM 置信度均值的最小间隔；小于该值时认为双峰不可靠，
        回退到固定 0.5 置信度边界，避免在单峰分布上过拟合阈值。

    Returns
    -------
    dict
        包含 ``threshold``、``strategy``、``gmm_confidence_means`` 和
        ``gmm_weights`` 的可序列化字典。
    """

    confidences = _confidence(probabilities).reshape(-1, 1)
    if len(confidences) < 4:
        return {"threshold": 0.5, "strategy": "confidence_bimodal_fallback"}

    try:
        # n_init=10 可降低 EM 初始化导致的偶然阈值漂移；random_state 固定保证论文复现实验稳定。
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(confidences)
    except Exception:
        return {"threshold": 0.5, "strategy": "confidence_bimodal_fallback"}

    means = sorted(gmm.means_.ravel().tolist())
    if abs(means[1] - means[0]) < float(min_mean_gap):
        return {
            "threshold": 0.5,
            "strategy": "confidence_bimodal_fallback",
            "gmm_confidence_means": means,
            "gmm_weights": gmm.weights_.tolist(),
        }

    # 只在两个置信度簇均值之间搜索 Bayes 边界；低于 0.5 没有拒判意义，高于 0.999 容易数值过严。
    lower = max(0.5, means[0])
    upper = min(0.999, means[1])
    if lower >= upper:
        return {
            "threshold": 0.5,
            "strategy": "confidence_bimodal_fallback",
            "gmm_confidence_means": means,
            "gmm_weights": gmm.weights_.tolist(),
        }

    candidates = np.linspace(lower, upper, 200)
    best_boundary = 0.5
    best_diff = float("inf")
    for threshold in candidates:
        # 两个分量后验最接近的位置就是无标签意义下的“低/高置信簇”分界。
        responsibilities = gmm.predict_proba(np.array([[threshold]]))[0]
        diff = abs(responsibilities[0] - responsibilities[1])
        if diff < best_diff:
            best_diff = diff
            best_boundary = float(threshold)

    return {
        "threshold": best_boundary,
        "strategy": "confidence_bimodal",
        "gmm_confidence_means": means,
        "gmm_weights": gmm.weights_.tolist(),
    }


def select_coverage_constrained_confidence_gmm_threshold(
    probabilities,
    *,
    min_acceptance=0.90,
    min_mean_gap=0.05,
):
    """带覆盖率下限的 confidence-GMM 拒判阈值。

    纯 GMM 边界在小样本目标域上可能过严，导致某些 target 的自动报告
    覆盖率接近 0。该策略先估计 confidence-GMM 的双峰边界，再用
    ``confidence_percentile`` 给出一个“至少接受 min_acceptance 比例校准样本”
    的上限阈值，最终取二者较小值。这样仍保留双峰解释性，同时避免
    部署时出现无样本可自动判读的退化情况。
    """

    if not 0.0 < float(min_acceptance) <= 1.0:
        raise ValueError("min_acceptance must stay in (0, 1]")

    gmm_result = select_unsupervised_confidence_gmm_threshold(
        probabilities,
        min_mean_gap=min_mean_gap,
    )
    percentile_result = select_unsupervised_confidence_threshold(
        probabilities,
        percentile=min_acceptance,
    )

    gmm_threshold = float(gmm_result["threshold"])
    percentile_threshold = float(percentile_result["threshold"])
    threshold = min(gmm_threshold, percentile_threshold)

    result = {
        "threshold": threshold,
        "strategy": "coverage_constrained_confidence_bimodal",
        "min_acceptance": float(min_acceptance),
        "cap_applied": bool(percentile_threshold < gmm_threshold),
        "gmm_threshold": gmm_threshold,
        "percentile_threshold": percentile_threshold,
        "gmm_strategy": gmm_result.get("strategy"),
        "percentile_strategy": percentile_result.get("strategy"),
    }
    if "gmm_confidence_means" in gmm_result:
        result["gmm_confidence_means"] = gmm_result["gmm_confidence_means"]
    if "gmm_weights" in gmm_result:
        result["gmm_weights"] = gmm_result["gmm_weights"]
    return result


def select_unsupervised_confidence_threshold(probabilities, percentile=0.80):
    """Unsupervised rejection threshold via confidence percentile.

    Computes per-sample confidence ``max(p, 1-p)`` and returns the
    *(1 - percentile)* quantile as the rejection threshold.  At inference
    time, samples whose confidence falls below this threshold are flagged
    for rejection.

    Parameters
    ----------
    percentile : float
        Target acceptance fraction (default 0.80 -> reject bottom 20%).

    Returns
    -------
    dict
        Keys: *threshold*, *strategy* (``"confidence_percentile"``),
        *percentile*, *actual_pass_rate*.
    """
    confs = _confidence(probabilities)
    if len(confs) == 0:
        return {"threshold": 0.5, "strategy": "confidence_percentile", "percentile": float(percentile)}

    quantile = 1.0 - float(percentile)
    threshold = float(np.quantile(confs, max(0.0, min(1.0, quantile))))
    actual_pass_rate = float(np.mean(confs >= threshold))

    return {
        "threshold": threshold,
        "strategy": "confidence_percentile",
        "percentile": float(percentile),
        "actual_pass_rate": actual_pass_rate,
    }
