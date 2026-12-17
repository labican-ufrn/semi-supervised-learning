import numpy as np
from scipy.stats import entropy

from mlabican.monitoring.base import (
    HealthReport,
    ModelHealthMonitor,
)


class StabilityMonitor(ModelHealthMonitor):
    """
    Monitors unlabeled prediction uncertainty via normalized Shannon
    entropy.

    Configure entropy cutoffs, spike sensitivity, and convergence window.
    Evaluates model stability during semi-supervised training by measuring
    the normalized entropy of predicted class probabilities on unlabeled
    samples, tracking sudden uncertainty spikes and convergence over time.

    other attributes described in :class:`ModelHealthMonitor`.

    Attributes:
        high_entropy_cutoff (float, optional): The normalized entropy
            threshold above which an unlabeled prediction is considered
            highly uncertain. Defaults to 0.85.
        spike_threshold (float, optional): The minimum positive increase
            in risk score between consecutive checks required to flag an
            instability spike. Defaults to 0.05.
        convergence (float, optional): The maximum standard deviation
            allowed across trailing scores to consider the training
            state converged. Defaults to 0.005.
        window: Number of recent smoothed iterations considered for the
            calculation of the standard deviation. Must be >= 2 to allow
            sample size calculation (ddof=1). Larger values make
            detection more conservative.
        patience: Number of consecutive checks in which the variation
            must remain below `convergence` before confirming convergence.
            Prevents premature stops at temporary plateaus. Defaults to 3.
    """

    def __init__(
        self,
        high_entropy_cutoff: float = 0.85,
        spike_threshold: float = 0.05,
        convergence: float = 0.005,
        window: int = 3,
        patience: int = 3,
    ) -> None:
        super().__init__(
            spike_threshold=spike_threshold,
            convergence_threshold=convergence,
            window=window,
            patience=patience,
        )
        self.high_entropy_cutoff = high_entropy_cutoff

    def check_health(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
        probabilities: np.ndarray,
    ) -> float:
        unlabeled_count = int(np.sum(~labeled_mask))
        n_classes = None if probabilities is None else probabilities.shape[1]

        if probabilities is None or unlabeled_count == 0 or n_classes == 1:
            self.last_report = HealthReport(
                score=0.0,
                is_converged=False,
                is_spike=False,
                decision_change_rate=None,
                details={
                    'hard_ratio': 0.0,
                    'unlabeled_count': unlabeled_count,
                },
            )
            return self.last_report.score

        # Instance-level normalized entropy
        norm_entropy = entropy(probabilities, axis=1) / np.log(n_classes)
        mean_entropy = float(np.mean(norm_entropy))

        # Whole-set aggregations
        hard_ratio = float(np.mean(norm_entropy > self.high_entropy_cutoff))
        prev_entropy = self._history[-1] if self._history else 0.0

        delta = mean_entropy - prev_entropy

        is_spike = self._is_spike(mean_entropy)
        self._history.append(mean_entropy)

        self.last_report = HealthReport(
            score=mean_entropy,
            is_converged=self._is_converged(),
            is_spike=is_spike,
            decision_change_rate=None,
            details={
                'unlabeled_count': unlabeled_count,
                'hard_ratio': hard_ratio,
                'delta': float(delta),
            },
        )

        return self.last_report.score
