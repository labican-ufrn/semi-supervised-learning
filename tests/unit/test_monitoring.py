from unittest import TestCase

import numpy as np

from mlabican.monitoring.base import ModelHealthMonitor


class DummyModelHealthMonitor(ModelHealthMonitor):
    def check_health(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
        probabilities: np.ndarray | None = None,
    ) -> float:
        return 0.5


class UnimplementedModelHealthMonitor(ModelHealthMonitor):
    def check_health(
        self,
        transduction: np.ndarray,
        labeled_mask: np.ndarray,
        probabilities: np.ndarray | None = None,
    ) -> float:
        return super().check_health(transduction, labeled_mask, probabilities)


class TestModelHealthMonitor(TestCase):

    def test_should_raise_type_error_when_instantiated(self):
        with self.assertRaises(TypeError):
            ModelHealthMonitor()

    def test_should_raise_not_implemented_error_when_check_health_is_called(
        self,
    ):
        monitor = UnimplementedModelHealthMonitor()
        with self.assertRaises(NotImplementedError):
            monitor.check_health(
                transduction=np.array([0.1, 0.9]),
                labeled_mask=np.array([True, False]),
                probabilities=None
            )

    def test_should_return_true_when_is_spike_current_score_is_higher_than_thr(
        self,
    ):
        monitor = DummyModelHealthMonitor()
        monitor._history = [0.4]

        self.assertTrue(monitor._is_spike(
            current_score=0.9,
            threshold=0.3,
        ))

    def test_should_return_false_when_is_spike_current_score_is_lower_than_thr(
        self,
    ):
        monitor = DummyModelHealthMonitor()
        monitor._history = [0.8]

        self.assertFalse(monitor._is_spike(
            current_score=0.9,
            threshold=0.3,
        ))

    def test_should_return_false_when_is_spike_does_not_exists_history(
            self,
        ):
            monitor = DummyModelHealthMonitor()
            monitor._history = []

            self.assertFalse(monitor._is_spike(
                current_score=0.9,
                threshold=0.3,
            ))

    def test_should_return_true_when_is_converged_history_is_higher_than_tolerance(
        self,
    ):
        monitor = DummyModelHealthMonitor()
        monitor._history = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        self.assertTrue(monitor._is_converged(
            patience=1,
            tolerance=1,
        ))

    def test_should_return_false_when_is_converged_history_is_lower_than_tolerance(
        self,
    ):
        monitor = DummyModelHealthMonitor()
        monitor._history = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        self.assertFalse(monitor._is_converged(
            patience=9,
            tolerance=0.1,
        ))

    def test_should_return_false_when_is_converged_does_not_has_enough_history(
            self,
        ):
            monitor = DummyModelHealthMonitor()
            monitor._history = []

            self.assertFalse(monitor._is_converged(
                patience=9,
                tolerance=0.3,
            ))
