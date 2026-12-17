from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class HealthReport:
    """Stores health metrics and state signals produced by a monitor."""

    score: float
    is_converged: bool
    is_spike: bool
    decision_change_rate: float
    details: dict[str, float | int]

    def __post_init__(self) -> None:
        if not isinstance(self.details, MappingProxyType):
            object.__setattr__(
                self,
                'details',
                MappingProxyType(dict(self.details)),
            )


class ModelHealthMonitor(ABC):
    """
    Base interface for monitoring health during semi-supervised training.

    Provides an abstract contract and shared state-tracking utilities for
    evaluating model stability, label drift, and convergence across
    iterative training steps.

    Attributes:
        last_report: The most recent detailed health evaluation report, or
            None if no health check has been executed yet.
        history: A chronological list of recorded risk scores from past
            health checks, ranging from 0.0 to 1.0.
        window: Number of recent smoothed iterations considered for the
            calculation of the standard deviation. Must be >= 2 to allow
            sample size calculation (ddof=1). Larger values make
            detection more conservative.
        patience: Number of consecutive checks in which the variation
            must remain below `convergence` before confirming convergence.
            Prevents premature stops at temporary plateaus.

    Raises:
        ValueError: minimum acceptable values for the parameters
            - `window < 2`
            - `patience < 2`
            - `spike_threshold < 0`
            - `convergence_threshold < 0`
    """

    def __init__(
        self,
        spike_threshold: float,
        convergence_threshold: float,
        window: int,
        patience: int,
    ):
        if window < 2:
            raise ValueError('window must be at least 2.')
        if patience < 2:
            raise ValueError('patience must be at least 2.')
        if convergence_threshold <= 0:
            raise ValueError('convergence_threshold must be non-negative.')
        if spike_threshold <= 0:
            raise ValueError('spike_threshold must be non-negative.')

        self.last_report: HealthReport | None = None
        self._history: list[float]
        self.spike_threshold = spike_threshold
        self.convergence_threshold = convergence_threshold
        self.patience = patience
        self.window = window
        self._stable_steps: int

        self.reset()

    def reset(self):
        self._history = []
        self._stable_steps = 0

    @abstractmethod
    def check_health(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
        probabilities: np.ndarray,
    ) -> float:
        """Evaluate model health, update `last_report`, and return a
        risk score.

        Analyzes current label assignments and optional class
        probability distributions against known ground-truth masks to
        quantify training instability or concept drift. Concrete
        subclasses must implement this method and update `self.last_report`
        and `self.history`.

        Args:
            transduction (np.ndarray): The current predicted or
                propagated labels for all samples.
            labeled_mask (np.ndarray): boolean array where True
                indicates initially labeled samples and False indicates
                unlabeled samples.
            probabilities (np.ndarray). Class probabilities.

        Raises:
            NotImplementedError: If you use superclass method.

        Returns:
            float: A score of drift/instability (0.0 to 1.0). A
            normalized risk score between 0.0 (completely stable) and
            1.0 (severe drift or instability).
        """

        raise NotImplementedError('implement me!')

    def _is_spike(
        self,
        current_score: float,
    ) -> bool:
        """Determines whether the current risk score represents a sudden
        spike.

        Compares the latest risk score against the most recently
        recorded entry in `self.history`. If no prior history exists, a
        spike cannot occur.

        Args:
            current_score (float): The newly computed risk score to
                evaluate.

        Returns:
            bool: True when the current score jumps above the previous
            one by threshold.
        """
        if not self._history:
            return False
        return bool(
            abs(current_score - self._history[-1]) > self.spike_threshold
        )

    def _is_converged(self) -> bool:
        """Checks whether recent risk scores have stabilized within
        convergence.

        Computes the standard deviation of the most recent `window`
        entries in `self.history` to detect whether model health
        fluctuations have settled.

        Returns:
            bool: True when the last `window` scores vary less than
                `convergence`. The true returns after `patience`
                consecutive times occurs.
        """
        if len(self._history) < self.window:
            return False

        std = np.std(self._history[-self.window :], ddof=1)

        if std < self.convergence_threshold:
            self._stable_steps += 1
        else:
            self._stable_steps = 0

        return self._stable_steps >= self.patience
