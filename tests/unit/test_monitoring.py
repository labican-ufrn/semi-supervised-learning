from unittest import TestCase

import numpy as np

from mlabican.monitoring.base import ModelHealthMonitor
from mlabican.monitoring.prediction import PredictionDriftMonitor
from mlabican.monitoring.stability import StabilityMonitor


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
    def setUp(self):
        self.monitor = DummyModelHealthMonitor(
            spike_threshold=0.2,
            convergence_threshold=0.004,
            window=4,
            patience=4,
        )

    def test_should_raise_value_error_when_health_monitor_instantiated(self):
        with self.assertRaises(ValueError):
            self.monitor = DummyModelHealthMonitor(
                spike_threshold=0.2,
                convergence_threshold=-0.004,
                window=4,
                patience=4,
            )

        with self.assertRaises(ValueError):
            self.monitor = DummyModelHealthMonitor(
                spike_threshold=0.2,
                convergence_threshold=0.004,
                window=1,
                patience=4,
            )

        with self.assertRaises(ValueError):
            self.monitor = DummyModelHealthMonitor(
                spike_threshold=0.2,
                convergence_threshold=0.004,
                window=4,
                patience=1,
            )

        with self.assertRaises(ValueError):
            self.monitor = DummyModelHealthMonitor(
                spike_threshold=-0.2,
                convergence_threshold=0.004,
                window=4,
                patience=4,
            )

    def test_should_raise_type_error_when_instantiated(self):
        with self.assertRaises(TypeError):
            ModelHealthMonitor()

    def test_should_raise_not_implemented_error_when_check_health_is_called(
        self,
    ):
        monitor = UnimplementedModelHealthMonitor(
            spike_threshold=0.2,
            convergence_threshold=0.004,
            window=4,
            patience=4,
        )
        with self.assertRaises(NotImplementedError):
            monitor.check_health(
                transduction=np.array([0.1, 0.9]),
                labeled_mask=np.array([True, False]),
                probabilities=None,
            )

    def test_should_return_true_when_is_spike_current_score_is_higher_than_thr(
        self,
    ):
        self.monitor._history = [0.4]
        self.monitor.spike_threshold = 0.3

        self.assertTrue(self.monitor._is_spike(current_score=0.9))

    def test_should_return_true_when_is_spike_history_is_higher_than_thr(
        self,
    ):
        self.monitor._history = [0.9]
        self.monitor.spike_threshold = 0.3

        self.assertTrue(self.monitor._is_spike(current_score=0.4))

    def test_should_return_false_when_is_spike_current_score_is_lower_than_thr(
        self,
    ):
        self.monitor._history = [0.8]
        self.monitor.spike_threshold = 0.3

        self.assertFalse(self.monitor._is_spike(current_score=0.9))

    def test_should_return_false_when_is_spike_does_not_exists_history(
        self,
    ):
        self.monitor._history = []
        self.monitor.spike_threshold = 0.3

        self.assertFalse(
            self.monitor._is_spike(
                current_score=0.9,
            )
        )

    def test_should_return_true_when_is_converged_history_is_higher_than_tolerance(
        self,
    ):
        self.monitor._history = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        self.monitor.patience = 1
        self.monitor.convergence_threshold = 1
        self.monitor._stable_steps = 3

        self.assertTrue(self.monitor._is_converged())

    def test_should_return_false_when_is_converged_history_is_lower_than_tolerance(
        self,
    ):
        self.monitor._history = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        self.monitor.patience = 9
        self.monitor.convergence = 0.1

        self.assertFalse(self.monitor._is_converged())

    def test_should_return_false_when_is_converged_does_not_has_enough_history(
        self,
    ):
        self.monitor._history = []
        self.monitor.patience = 9
        self.monitor.convergence = 0.3

        self.assertFalse(self.monitor._is_converged())


class TestStabilityMonitor(TestCase):
    def setUp(self):
        self.monitor = StabilityMonitor()

    def test_check_health_should_return_score_zero_when_condition_fails(self):
        except_score: float = 0.0
        except_details: dict[str, int | float] = {
            'hard_ratio': 0.0,
            'unlabeled_count': 0,
        }

        test_cases = [
            {
                'name': 'empty_arrays_with_proba',
                'transduction': np.array([]),
                'labeled_mask': np.array([], dtype=bool),
                'proba': np.array([[0.9, 0.1]]),
            },
            {
                'name': 'empty_arrays_with_none_proba',
                'transduction': np.array([]),
                'labeled_mask': np.array([], dtype=bool),
                'proba': None,
            },
            {
                'name': 'all_instances_labeled',
                'transduction': np.array([0, 1]),
                'labeled_mask': np.array([True, True], dtype=bool),
                'proba': np.array([[0.9, 0.1], [0.2, 0.8]]),
            },
        ]

        for case in test_cases:
            with self.subTest(case=case['name']):
                self.setUp()

                score = self.monitor.check_health(
                    transduction=case['transduction'],
                    labeled_mask=case['labeled_mask'],
                    probabilities=case['proba'],
                )

                self.assertEqual(score, except_score)

                self.assertDictEqual(
                    dict(self.monitor.last_report.details),
                    except_details,
                )
                self.assertFalse(self.monitor.last_report.is_converged)
                self.assertFalse(self.monitor.last_report.is_spike)
                self.assertListEqual(self.monitor._history, [])

    def test_check_health_should_score_zero_when_proba_none_but_has_unlabeled(
        self,
    ):
        except_score: float = 0.0
        except_details: dict[str, int | float] = {
            'hard_ratio': 0.0,
            'unlabeled_count': 1,
        }

        score = self.monitor.check_health(
            transduction=np.array([0, 1]),
            labeled_mask=np.array([True, False], dtype=bool),
            probabilities=None,
        )

        self.assertEqual(score, except_score)

        self.assertDictEqual(
            dict(self.monitor.last_report.details),
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListEqual(self.monitor._history, [])

    def test_check_health_should_return_one_when_all_labels_are_equal(self):
        expected_score: float = 1.0
        except_details: dict[str, int | float] = {
            'delta': 1.0,
            'hard_ratio': 1.0,
            'unlabeled_count': 3,
        }
        expected_history: list[float] = [expected_score]

        transduction = np.array([-1, -1, -1])
        mask = transduction != -1

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            probabilities=np.array(
                [
                    [0.5, 0.5],
                    [0.5, 0.5],
                    [0.5, 0.5],
                ]
            ),
        )
        self.assertEqual(score, expected_score)

        self.assertDictEqual(
            dict(self.monitor.last_report.details),
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListEqual(self.monitor._history, expected_history)

    def test_should_return_zero_when_full_confidence_is_provided(self):
        expected_score: float = 0.0
        except_details: dict[str, int | float] = {
            'delta': 0.0,
            'hard_ratio': 0.0,
            'unlabeled_count': 2,
        }
        expected_history: list[float] = [expected_score]

        transduction = np.array([-1, -1])
        mask = transduction != -1

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            probabilities=np.array(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                ]
            ),
        )
        self.assertAlmostEqual(score, expected_score)

        self.assertDictEqual(
            dict(self.monitor.last_report.details),
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListEqual(self.monitor._history, expected_history)

    def test_should_return_score_between_0_and_1(self):
        expected_score: float = 0.75
        except_details: dict[str, int | float] = {
            'delta': 0.75,
            'hard_ratio': 0.75,
            'unlabeled_count': 2,
        }
        expected_history: list[float] = [expected_score]

        transduction = np.array([-1, -1])
        mask = transduction != -1
        prob = np.array(
            [
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [1.0, 0.0],
            ]
        )

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            probabilities=prob,
        )

        self.assertAlmostEqual(score, expected_score, places=5)

        self.assertDictEqual(
            dict(self.monitor.last_report.details),
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListEqual(self.monitor._history, expected_history)

    def test_should_return_is_spike_and_score_between_0_and_1(self):
        self.monitor = StabilityMonitor()

        expected_score: float = 0.75
        except_details: dict[str, int | float] = {
            'delta': 0.75,
            'hard_ratio': 0.75,
            'unlabeled_count': 2,
        }
        expected_history: list[float] = [0.0, expected_score]

        transduction = np.array([-1, -1])
        mask = transduction != -1
        prob = np.array(
            [
                [0.5, 0.5],
                [0.5, 0.5],
                [1.0, 0.0],
                [0.5, 0.5],
            ]
        )

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            probabilities=np.array(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                ]
            ),
        )

        score = self.monitor.check_health(
            transduction=transduction, labeled_mask=mask, probabilities=prob
        )

        self.assertAlmostEqual(score, expected_score, places=5)

        self.assertDictEqual(
            dict(self.monitor.last_report.details),
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertTrue(self.monitor.last_report.is_spike)
        self.assertListEqual(self.monitor._history, expected_history)

    def test_should_return_is_convergence_and_score_between_0_and_1(self):
        self.monitor = StabilityMonitor(patience=2, convergence=0.4)

        expected_score: float = 0.75
        except_details: dict[str, int | float] = {
            'delta': 0.0,
            'hard_ratio': 0.75,
            'unlabeled_count': 2,
        }
        expected_history: list[float] = [expected_score] * 4

        transduction = np.array([-1, -1])
        mask = transduction != -1
        prob = np.array(
            [
                [0.5, 0.5],
                [0.5, 0.5],
                [1.0, 0.0],
                [0.5, 0.5],
            ]
        )

        for _ in range(3):
            self.monitor.check_health(
                transduction=transduction,
                labeled_mask=mask,
                probabilities=prob,
            )

        score = self.monitor.check_health(
            transduction=transduction, labeled_mask=mask, probabilities=prob
        )

        self.assertAlmostEqual(score, expected_score, places=5)

        self.assertDictEqual(
            dict(self.monitor.last_report.details),
            except_details,
        )
        self.assertTrue(self.monitor.last_report.is_converged)
        self.assertEqual(self.monitor._stable_steps, 2)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListEqual(self.monitor._history, expected_history)


class TestPredictionDriftMonitor(TestCase):
    def setUp(self):
        self.monitor = PredictionDriftMonitor()
        self.dummy_proba = np.array([])

    def test_invalid_score_mode_raises_value_error(self):
        with self.assertRaises(ValueError):
            PredictionDriftMonitor(score_mode='invalid_mode')

    def test_score_mode_setter_validates_runtime_changes(self):
        monitor = PredictionDriftMonitor(score_mode='aggregate')
        with self.assertRaises(ValueError):
            monitor.score_mode = 'entropy'

    def test_first_call_initializes_baseline_and_returns_zero(self):
        expected_score: float = 0.0
        expected_decision_change_rate: float = 0.0
        expected_hist: list[float] = []

        transduction = np.array([0, 1, 0, 1])
        labeled_mask = np.array([True, True, False, False])

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=labeled_mask,
            probabilities=self.dummy_proba,
        )

        self.assertEqual(score, expected_score)
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertEqual(
            self.monitor.last_report.decision_change_rate,
            expected_decision_change_rate,
        )
        self.assertListEqual(self.monitor._history, expected_hist)

    # --- 3. Core Flip Rate & Score Mode Logic ---

    def test_no_flips_between_iterations_returns_zero(self):
        expected_score: float = 0.0
        expected_decision_change_rate: float = 0.0
        expected_hist: list[float] = [expected_score]

        expected_details: dict[str, int | float] = {
            'labeled_flips': 0,
            'labeled_flip_rate': 0.0,
            'unlabeled_flips': 0,
            'unlabeled_flip_rate': 0.0,
        }

        t = np.array([0, 1, 0, 1])
        mask = np.array([True, True, False, False])

        _ = self.monitor.check_health(t, mask, self.dummy_proba)
        score = self.monitor.check_health(
            t.copy(),
            mask.copy(),
            self.dummy_proba,
        )

        self.assertEqual(score, expected_score)
        self.assertDictEqual(
            dict(self.monitor.last_report.details), expected_details
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertEqual(
            self.monitor.last_report.decision_change_rate,
            expected_decision_change_rate,
        )
        self.assertListEqual(self.monitor._history, expected_hist)

    def test_all_samples_flip_returns_one(self):
        expected_score: float = 1.0
        expected_decision_change_rate: float = 1.0
        expected_hist: list[float] = [expected_score]

        expected_details: dict[str, int | float] = {
            'labeled_flips': 2,
            'labeled_flip_rate': 1.0,
            'unlabeled_flips': 2,
            'unlabeled_flip_rate': 1.0,
        }

        mask = np.array([True, True, False, False])

        self.monitor.check_health(
            np.array([0, 0, 0, 0]),
            mask,
            self.dummy_proba,
        )
        score = self.monitor.check_health(
            np.array([1, 1, 1, 1]),
            mask,
            self.dummy_proba,
        )

        self.assertEqual(score, expected_score)
        self.assertDictEqual(
            dict(self.monitor.last_report.details), expected_details
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertEqual(
            self.monitor.last_report.decision_change_rate,
            expected_decision_change_rate,
        )
        self.assertListEqual(self.monitor._history, expected_hist)

    def test_score_modes_isolate_labeled_vs_unlabeled_flips(self):
        # Setup: 2 labeled (1 flips -> 0.5), 2 unlabeled (0 flip -> 0.0), aggregate = 1/4 = 0.25
        mask = np.array([True, True, False, False])
        t1 = np.array([0, 0, 1, 1])
        t2 = np.array([1, 0, 1, 1])

        expected = {
            'labeled_flip_rate': 0.5,
            'unlabeled_flip_rate': 0.0,
            'aggregate': 0.25,
        }

        for mode, expected_score in expected.items():
            with self.subTest(score_mode=mode):
                monitor = PredictionDriftMonitor(score_mode=mode)
                monitor.check_health(t1, mask, self.dummy_proba)
                score = monitor.check_health(t2, mask, self.dummy_proba)

                self.assertEqual(score, expected_score)
                self.assertEqual(
                    monitor.last_report.decision_change_rate, 0.25
                )

    def test_newly_pseudo_labeled_samples_excluded_from_common_unlabeled(self):
        expected_score = 0.5

        expected_details: dict[str, int | float] = {
            'labeled_flips': 0,
            'labeled_flip_rate': 0.0,
            'unlabeled_flips': 1,
            'unlabeled_flip_rate': 1.0,
        }

        t1 = np.array([0, 0, 0, 0])
        m1 = np.array([True, False, False, False])

        t2 = np.array([0, 0, 1, 1])
        m2 = np.array([True, True, True, False])

        self.monitor.check_health(t1, m1, self.dummy_proba)
        score = self.monitor.check_health(t2, m2, self.dummy_proba)

        # Compared: idx 0 (labeled, no flip) + idx 3 (unlabeled, flipped) -> 1 / 2 = 0.5
        self.assertEqual(score, expected_score)
        self.assertDictEqual(
            dict(self.monitor.last_report.details), expected_details
        )

    def test_zero_denominator_when_all_samples_become_labeled(self):
        unlabeled_monitor = PredictionDriftMonitor(
            score_mode='unlabeled_flip_rate'
        )
        t = np.array([0, 1, 0, 1])
        m_all_true = np.array([True, True, True, True])

        unlabeled_monitor.check_health(t, m_all_true, self.dummy_proba)
        score = unlabeled_monitor.check_health(t, m_all_true, self.dummy_proba)

        self.assertEqual(score, 0.0)

    def test_zero_denominator_when_all_samples_become_unlabeled(self):
        labeled_monitor = PredictionDriftMonitor(
            score_mode='labeled_flip_rate'
        )
        t = np.array([0, 1, 0, 1])
        m_all_true = np.array([False, False, False, False])

        labeled_monitor.check_health(t, m_all_true, self.dummy_proba)
        score = labeled_monitor.check_health(t, m_all_true, self.dummy_proba)

        self.assertEqual(score, 0.0)

    # # --- 5. Temporal State: Spikes, Convergence & Defensive Copying ---

    def test_spike_detection_triggers_when_delta_exceeds_threshold(self):
        monitor = PredictionDriftMonitor(spike_threshold=0.20)
        mask = np.array([False, False, False, False])

        monitor.check_health(np.array([0, 0, 0, 0]), mask, None)
        s1 = monitor.check_health(np.array([1, 0, 0, 0]), mask, None)  # 0.25

        self.assertEqual(s1, 0.25)
        self.assertFalse(monitor.last_report.is_spike)

        s2 = monitor.check_health(np.array([0, 1, 1, 1]), mask, None)  # 1.00

        self.assertEqual(s2, 1.0)
        self.assertTrue(monitor.last_report.is_spike)

    def test_convergence_triggers_after_patience_stable_steps(self):
        monitor = PredictionDriftMonitor(convergence=0.01, patience=3)
        mask = np.array([False, False, False, False])

        score = monitor.check_health(np.array([0, 0, 0, 0]), mask, None)
        self.assertEqual(score, 0.0)

        score = monitor.check_health(np.array([1, 0, 0, 0]), mask, None)
        self.assertEqual(score, 0.25)
        self.assertFalse(monitor.last_report.is_converged)

        score = monitor.check_health(np.array([1, 1, 0, 0]), mask, None)
        self.assertEqual(score, 0.25)
        self.assertFalse(monitor.last_report.is_converged)

        score = monitor.check_health(np.array([1, 1, 1, 0]), mask, None)
        self.assertEqual(score, 0.25)
        self.assertFalse(monitor.last_report.is_converged)
        self.assertEqual(monitor._stable_steps, 1)

        score = monitor.check_health(np.array([1, 1, 1, 1]), mask, None)
        self.assertEqual(score, 0.25)
        self.assertFalse(monitor.last_report.is_converged)
        self.assertEqual(monitor._stable_steps, 2)

        score = monitor.check_health(np.array([1, 1, 1, 0]), mask, None)
        self.assertEqual(score, 0.25)
        self.assertTrue(monitor.last_report.is_converged)
        self.assertEqual(monitor._stable_steps, 3)

        score = monitor.check_health(np.array([1, 1, 1, 1]), mask, None)
        self.assertEqual(score, 0.25)
        self.assertTrue(monitor.last_report.is_converged)
        self.assertEqual(monitor._stable_steps, 4)
