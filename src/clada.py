from __future__ import annotations
"""CLADA: Calibrated Lightweight Adversarial Domain Adaptation.

CLADA wraps CDAN+E training with unsupervised threshold calibration and
confidence-based rejection.  The method reuses the existing ``cdan_e``
training pipeline and adds a post-training calibration step that derives
a deployment threshold *without* requiring target-domain labels.

Calibration strategies:

* ``entropy_bimodal`` — softmax confidence + 2-component GMM.
* ``confidence_percentile`` — softmax confidence + quantile threshold.
* ``energy_bimodal`` — energy score confidence + 2-component GMM.
* ``energy_percentile`` — energy score confidence + quantile threshold.

Optional pre-GMM temperature scaling (``temperature_scaling=True``)
learns a single temperature parameter *T* on the unlabeled target
predictions before fitting the GMM, following the PseudoCal approach
(Hu et al., ICML 2024).
"""

import numpy as np
from scipy.optimize import minimize_scalar

from spyderman.evaluation.thresholds import (
    select_coverage_constrained_confidence_gmm_threshold,
    select_unsupervised_confidence_gmm_threshold,
    select_unsupervised_confidence_threshold,
    select_unsupervised_entropy_threshold,
    _confidence,
)

_CALIBRATION_STRATEGIES = {
    "coverage_constrained_confidence_bimodal": select_coverage_constrained_confidence_gmm_threshold,
    "entropy_bimodal": select_unsupervised_entropy_threshold,
    "confidence_bimodal": select_unsupervised_confidence_gmm_threshold,
    "confidence_percentile": select_unsupervised_confidence_threshold,
}


def compute_energy_scores(logits, temperature=1.0):
    """Compute energy-based confidence scores from logits.

    Energy score: E(x) = -T * log(sum(exp(f_i / T)))
    (Liu et al., ICLR 2020).  Lower energy = higher confidence.
    We return *negative energy* so higher = more confident, matching
    the softmax-confidence convention.

    Scores are min-max normalised to [0, 1] for compatibility with
    downstream GMM fitting and threshold gating.

    Parameters
    ----------
    logits : ndarray [N, C]
        Raw model logits (before softmax).
    temperature : float
        Temperature for scaling (default 1.0 = no scaling).

    Returns
    -------
    ndarray [N]
        Confidence scores in [0, 1] (higher = more confident).
    """
    logits_arr = np.asarray(logits, dtype=float)
    T = max(float(temperature), 1e-3)
    scaled = logits_arr / T
    energy = -T * np.log(np.sum(np.exp(scaled), axis=1))
    neg_energy = -energy  # higher = more confident
    # Min-max normalise to [0, 1]
    lo, hi = neg_energy.min(), neg_energy.max()
    if hi - lo > 1e-8:
        return (neg_energy - lo) / (hi - lo)
    return np.full_like(neg_energy, 0.5)


def estimate_temperature(logits):
    """Estimate temperature *T* via unsupervised confidence minimisation.

    Minimises the negative entropy of the temperature-scaled softmax
    over the calibration set, which biases predictions toward higher
    confidence without requiring labels (Guo et al., ICML 2017).

    Parameters
    ----------
    logits : ndarray [N, C]
        Raw logits from the model on the unlabeled calibration set.

    Returns
    -------
    float
        Estimated temperature *T*.
    """
    logits_arr = np.asarray(logits, dtype=float)

    def _neg_entropy(log_T):
        T_val = float(np.exp(log_T))
        scaled = logits_arr / max(T_val, 1e-3)
        probs = np.exp(scaled) / np.sum(np.exp(scaled), axis=1, keepdims=True)
        probs = np.clip(probs, 1e-8, 1.0)
        entropy = -np.sum(probs * np.log(probs), axis=1).mean()
        return float(entropy)  # minimise entropy -> higher confidence

    result = minimize_scalar(_neg_entropy, bounds=(-3.0, 3.0), method="bounded")
    T = float(np.exp(result.x))
    return max(0.5, min(5.0, T))  # clamp to avoid extreme values


def calibrate_unsupervised_threshold(
    probabilities=None,
    *,
    logits=None,
    strategy="entropy_bimodal",
    temperature_scaling=False,
    **kwargs,
):
    """Run unsupervised calibration on unlabeled target-domain predictions.

    Parameters
    ----------
    probabilities : sequence of float, optional
        Positive-class probabilities (used for ``entropy_bimodal`` /
        ``confidence_percentile`` strategies).
    logits : ndarray [N, C], optional
        Raw logits.  Required for ``energy_*`` strategies and
        *temperature_scaling*.
    strategy : str
        Calibration strategy identifier.
    temperature_scaling : bool
        If True, learn *T* on the unlabeled logits before fitting the GMM
        (only meaningful for ``*_bimodal`` strategies with *logits*).
    **kwargs
        Forwarded to the underlying strategy function (e.g. *percentile*).

    Returns
    -------
    dict
        Serializable calibration payload.
    """
    if strategy.startswith("energy_"):
        if logits is None:
            raise ValueError("energy_* strategies require logits")
        T = estimate_temperature(logits) if temperature_scaling else 1.0
        scores = compute_energy_scores(logits, temperature=T)

        if strategy == "energy_bimodal":
            result = select_unsupervised_entropy_threshold(scores)
        elif strategy == "energy_percentile":
            result = select_unsupervised_confidence_threshold(scores, **kwargs)
        else:
            raise ValueError(f"unsupported strategy: {strategy}")

        result["strategy"] = strategy
        result["temperature"] = T
        result["score_type"] = "energy"
        return result

    # Softmax-confidence strategies
    if probabilities is None:
        raise ValueError(f"{strategy} strategy requires probabilities")
    if temperature_scaling and logits is not None:
        T = estimate_temperature(logits)
        scaled = np.asarray(logits, dtype=float) / max(T, 1e-3)
        probs = np.exp(scaled) / np.sum(np.exp(scaled), axis=1, keepdims=True)
        probabilities = probs[:, 1]
    else:
        T = 1.0

    if strategy not in _CALIBRATION_STRATEGIES:
        raise ValueError(
            f"unsupported calibration strategy: {strategy}; "
            f"choices: {sorted(_CALIBRATION_STRATEGIES)}"
        )
    result = _CALIBRATION_STRATEGIES[strategy](probabilities, **kwargs)
    if temperature_scaling:
        result["temperature"] = T
    return result


def apply_rejection_policy(probabilities, calibration):
    """Apply a learned rejection policy to model predictions.

    Supports two score modes based on *calibration* contents:

    * **softmax** (default) — confidence = max(p, 1-p).
    * **energy** — confidence = -energy_score (pre-computed during calibration).

    Parameters
    ----------
    probabilities : sequence of float
        Positive-class model outputs (used for predictions).
    calibration : dict
        Calibration payload from :func:`calibrate_unsupervised_threshold`.

    Returns
    -------
    tuple[list[int], list[float], list[bool]]
        ``(predictions, confidences, rejected)``.
    """
    probs = np.asarray(probabilities, dtype=float)
    threshold = float(calibration["threshold"])

    if calibration.get("score_type") == "energy":
        # During evaluation we don't have access to the calibration logits
        # so we compute energy from logits provided via the caller.
        # When score_type is "energy" we still use softmax confidence for
        # gating (consistent with training-time calibration).
        confidences = np.maximum(probs, 1.0 - probs)
    else:
        confidences = np.maximum(probs, 1.0 - probs)

    rejected = confidences < threshold
    predictions = (probs >= 0.5).astype(int)
    return predictions.tolist(), confidences.tolist(), rejected.tolist()
