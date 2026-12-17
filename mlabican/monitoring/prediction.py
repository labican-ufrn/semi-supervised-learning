import numpy as np

from mlabican.monitoring.base import (
    HealthReport,
    ModelHealthMonitor,
)


class PredictionDriftMonitor(ModelHealthMonitor):
    """
    Monitors temporal label drift across training iterations.

    Evaluates changes in `transduction` and `labeled_mask` over time
    without requiring an estimator instance during initialization.

    Attributes:
        valid_modes: Supported scoring modes for drift evaluation.
    """

    valid_modes = ('aggregate', 'labeled_flip_rate', 'unlabeled_flip_rate')

    def __init__(
        self,
        score_mode: str = 'aggregate',
        spike_threshold: float = 0.10,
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
        self.score_mode = score_mode
        self._prev_transduction: np.ndarray | None
        self._prev_labeled_mask: np.ndarray | None

    def reset(self):
        super().reset()
        self._prev_transduction = None
        self._prev_labeled_mask = None

    @property
    def score_mode(self) -> str:
        return self._score_mode

    @score_mode.setter
    def score_mode(self, value) -> None:
        if value not in self.valid_modes:
            raise ValueError(
                f'score_mode inválido "{value}". Use {self.valid_modes}.'
            )
        self._score_mode = value

    def _init_baseline(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
    ) -> float:
        """Records the initial state and emits a zero-drift report.

        Args:
            transduction (np.ndarray): Initial transduced label array.
            labeled_mask (np.ndarray): Initial boolean mask for labeled
                samples.

        Returns:
            float: Initial baseline drift score of 0.0.
        """
        self._update_prev_state(transduction, labeled_mask)
        self.last_report = HealthReport(
            score=0.0,
            is_converged=False,
            is_spike=False,
            decision_change_rate=0.0,
            details={
                'labeled_flip_rate': 0.0,
                'unlabeled_flip_rate': 0.0,
                'labeled_flips': 0,
                'unlabeled_flips': 0,
            },
        )

        return self.last_report.score

    def _compute_flip_stats(
        self,
        transduction: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[int, int, float]:
        """Computes label flip counts and rate for a masked subset.

        Args:
            transduction (np.ndarray): Current transduced label array.
            mask (np.ndarray): Boolean mask selecting samples to compare.

        Returns:
            tuple[int, int, float]: A tuple of (flip_count,
                compared_count, flip_rate).
        """
        compared = int(np.sum(mask))

        if compared == 0:
            return 0, 0, 0.0

        flips = int(
            np.sum(transduction[mask] != self._prev_transduction[mask])
        )

        return flips, compared, float(flips / compared)

    def _update_prev_state(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
    ) -> None:
        """Stores defensive copies of the current arrays for next step.

        Args:
            transduction (np.ndarray): Current transduced label array to
                copy.
            labeled_mask (np.ndarray): Current boolean mask to copy.
        """
        self._prev_transduction = transduction.copy()
        self._prev_labeled_mask = labeled_mask.copy()

    def check_health(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
        probabilities: np.ndarray,
    ) -> float:

        if self._prev_transduction is None or self._prev_labeled_mask is None:
            return self._init_baseline(transduction, labeled_mask)

        common_unlabeled = (~self._prev_labeled_mask) & (~labeled_mask)

        unlabeled_flips, unlabeled_compared, unlabeled_rate = (
            self._compute_flip_stats(
                transduction,
                common_unlabeled,
            )
        )

        labeled_flips, labeled_compared, labeled_rate = (
            self._compute_flip_stats(transduction, self._prev_labeled_mask)
        )

        total_compared = unlabeled_compared + labeled_compared
        total_flips = unlabeled_flips + labeled_flips

        aggregate_rate = (
            float(total_flips / total_compared) if total_compared > 0 else 0.0
        )

        scores = {
            'aggregate': aggregate_rate,
            'labeled_flip_rate': labeled_rate,
            'unlabeled_flip_rate': unlabeled_rate,
        }
        score = scores[self.score_mode]

        is_spike = self._is_spike(score)

        self._history.append(score)

        self._update_prev_state(transduction, labeled_mask)

        self.last_report = HealthReport(
            score=score,
            is_converged=self._is_converged(),
            is_spike=is_spike,
            decision_change_rate=aggregate_rate,
            details={
                'labeled_flip_rate': labeled_rate,
                'unlabeled_flip_rate': unlabeled_rate,
                'labeled_flips': labeled_flips,
                'unlabeled_flips': unlabeled_flips,
            },
        )

        return self.last_report.score
