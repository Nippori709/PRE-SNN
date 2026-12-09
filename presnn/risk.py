"""Finite-sample calibration for harmful early-exit risk.

The harmful event is an incorrect stopped prediction that would have been
correct at the full observation horizon. Candidate thresholds are fixed
before calibration; Bonferroni-adjusted exact binomial upper bounds control
the family-wise error level under the stated exchangeability assumptions.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

DEFAULT_THRESHOLDS = (0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.999, 2.0)


def one_sided_binomial_upper(errors: int, count: int, miscoverage: float) -> float:
    """Clopper--Pearson one-sided upper confidence bound."""
    if not (0 <= errors <= count and count > 0 and 0 < miscoverage < 1):
        raise ValueError('Invalid binomial parameters')
    if errors == count:
        return 1.0
    return float(beta.ppf(1.0 - miscoverage, errors + 1, count - errors))


def candidate_statistics(
    logits: np.ndarray,
    spike_rates: np.ndarray,
    labels: np.ndarray,
    input_macs: float,
    event_macs: np.ndarray,
    thresholds=DEFAULT_THRESHOLDS,
    warmup_steps: int = 2,
) -> list[dict]:
    """Compute per-threshold, per-packet harmful events and simulated costs.

    ``logits`` has shape [packets, steps, emitters]; ``spike_rates`` has shape
    [packets, steps, 5] with one activity fraction per spiking layer.
    """
    logits = np.asarray(logits, dtype=np.float64)
    spike_rates = np.asarray(spike_rates, dtype=np.float64)
    labels = np.asarray(labels).reshape(-1)
    event_macs = np.asarray(event_macs, dtype=np.float64)
    if logits.ndim != 3 or spike_rates.shape[:2] != logits.shape[:2]:
        raise ValueError('Logits and spike rates must share packet and step dimensions')
    n, steps, _ = logits.shape
    if n == 0 or labels.shape != (n,) or spike_rates.shape[-1] != event_macs.size:
        raise ValueError('Inconsistent labels or layer operation weights')
    stable = logits - logits.max(-1, keepdims=True)
    exponent = np.exp(stable)
    confidence = exponent.max(-1) / exponent.sum(-1)
    preds = logits.argmax(-1)
    full_correct = preds[:, -1] == labels
    step_ops = float(input_macs) + np.einsum('ntj,j->nt', spike_rates, event_macs)
    cumulative_ops = step_ops.cumsum(axis=1)
    item = np.arange(n)
    output = []
    for theta in thresholds:
        valid = confidence >= float(theta)
        valid[:, :min(steps, int(warmup_steps))] = False
        valid[:, -1] = True
        stop_index = valid.argmax(1)
        early = stop_index < steps - 1
        correct = preds[item, stop_index] == labels
        harmful = early & ~correct & full_correct
        output.append({
            'threshold': float(theta),
            'harmful': harmful.astype(np.uint8),
            'correct': correct.astype(np.uint8),
            'full_correct': full_correct.astype(np.uint8),
            'steps': (stop_index + 1).astype(np.int64),
            'max_steps': steps,
            'ops': cumulative_ops[item, stop_index],
            'full_ops': cumulative_ops[:, -1],
        })
    return output


def summarize_candidate(row: dict, indices: np.ndarray | None = None) -> dict:
    if indices is None:
        indices = np.arange(len(row['harmful']))
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        raise ValueError('An empty evaluation set is not permitted')
    return {
        'threshold': row['threshold'],
        'samples': int(len(indices)),
        'harmful_count': int(row['harmful'][indices].sum()),
        'harmful_rate': float(row['harmful'][indices].mean()),
        'accuracy': float(row['correct'][indices].mean()),
        'full_accuracy': float(row['full_correct'][indices].mean()),
        'mean_observation_steps': float(row['steps'][indices].mean()),
        'rf_sample_reduction': 1.0 - float(row['steps'][indices].mean()) / float(row['max_steps']),
        'mean_simulated_ops': float(row['ops'][indices].mean()),
        'ops_reduction': 1.0 - float(row['ops'][indices].mean() / row['full_ops'][indices].mean()),
    }


def calibrate_harmful_risk(
    candidates: list[dict],
    calibration_indices: np.ndarray,
    risk_budget: float = 0.01,
    family_miscoverage: float = 0.05,
) -> dict:
    """Choose minimum measured Ops among confidence-bound-certified policies.

    A threshold above one never exits early and has deterministically zero
    harmful-exit risk, independent of calibration-set size.
    """
    if not candidates or not (0 < risk_budget < 1 and 0 < family_miscoverage < 1):
        raise ValueError('Invalid candidates or calibration limits')
    indices = np.asarray(calibration_indices, dtype=np.int64)
    if len(indices) == 0:
        raise ValueError('Calibration indices must not be empty')
    rows = []
    for candidate in candidates:
        summary = summarize_candidate(candidate, indices)
        if candidate['threshold'] > 1.0:
            upper = 0.0
        else:
            upper = one_sided_binomial_upper(
                summary['harmful_count'], len(indices), family_miscoverage / len(candidates)
            )
        summary['harmful_risk_upper'] = upper
        summary['certified'] = bool(upper <= risk_budget + 1e-12)
        rows.append(summary)
    feasible = [row for row in rows if row['certified']]
    if not feasible:
        raise RuntimeError('No safe fallback: include a full-horizon threshold above 1.0')
    chosen = min(feasible, key=lambda row: (row['mean_simulated_ops'], -row['accuracy'], row['threshold']))
    return {
        'threshold': chosen['threshold'],
        'risk_budget': risk_budget,
        'confidence_level': 1.0 - family_miscoverage,
        'selected_calibration': chosen,
        'candidates': rows,
    }
