from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class HealthReport:
    """Stores health metrics and state signals produced by a monitor."""

    score: float
    is_converged: bool = False
    is_spike: bool = False
    decision_change_rate: float | None = None
    details: dict[str, float | int] = field(default_factory=dict)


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
    """

    def __init__(
        self,
        spike_threshold: float,
        convergence: float,
        patience: int,
    ):
        self.last_report: HealthReport | None = None
        self._history: list[float] = []
        self.spike_threshold = spike_threshold
        self.convergence = convergence
        self.patience = patience

    @abstractmethod
    def check_health(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
        probabilities: np.ndarray | None = None,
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
            probabilities (np.ndarray | None). Class probabilities.
                Defaults to None.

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
        threshold: float,
    ) -> bool:
        """Determines whether the current risk score represents a sudden
        spike.

        Compares the latest risk score against the most recently
        recorded entry in `self.history`. If no prior history exists, a
        spike cannot occur.

        Args:
            current_score (float): The newly computed risk score to
                evaluate.
            threshold (float): The minimum positive difference required
                between the current score and the previous score to
                classify as a spike.

        Returns:
            bool: True when the current score jumps above the previous
            one by threshold.
        """
        if not self._history:
            return False
        return bool((current_score - self._history[-1]) > threshold)

    def _is_converged(
        self,
        patience: int,
        tolerance: float,
    ) -> bool:
        """Checks whether recent risk scores have stabilized within
        tolerance.

        Computes the standard deviation of the most recent `patience`
        entries in `self.history` to detect whether model health
        fluctuations have settled.

        Args:
            patience (int): The number of consecutive trailing history
                entries required to evaluate convergence.
            tolerance (float): The upper bound for the standard
                deviation of the trailing scores to be considered
                converged.

        Returns:
            bool: True when the last `patience` scores vary less than `tolerance`.
        """
        if len(self._history) < patience:
            return False
        return bool(np.std(self._history[-patience:]) < tolerance)
