from unittest import TestCase

import numpy as np

from mlabican.monitoring.base import ModelHealthMonitor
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


class TestStabilityMonitor(TestCase):
    def assertListAlmostEqual(self, list1, list2, places=7, delta=None):
        self.assertEqual(len(list1), len(list2), 'Lists have different lengths')
        for i, (a, b) in enumerate(zip(list1, list2)):
            with self.subTest(index=i):
                self.assertAlmostEqual(a, b, places=places, delta=delta)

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
                    proba=case['proba'],
                )

                self.assertEqual(score, except_score)

                self.assertDictEqual(
                    self.monitor.last_report.details,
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
            transduction= np.array([0, 1]),
            labeled_mask=np.array([True, False], dtype=bool),
            proba=None,
        )

        self.assertEqual(score, except_score)

        self.assertDictEqual(
            self.monitor.last_report.details,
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
            proba=np.array([
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
            ]),
        )
        self.assertEqual(score, expected_score)

        self.assertDictEqual(
            self.monitor.last_report.details,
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
            proba=np.array([
                [1.0, 0.0],
                [1.0, 0.0],
            ])
        )
        self.assertAlmostEqual(score, expected_score)

        self.assertDictEqual(
            self.monitor.last_report.details,
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListEqual(self.monitor._history, expected_history)

    def test_should_return_score_between_0_and_1(self):
        expected_score: float = 0.56793
        except_details: dict[str, int | float] = {
            'delta': 0.5679292060931387,
            'hard_ratio': 0.25,
            'unlabeled_count': 2,
        }
        expected_history: list[float] = [expected_score]

        transduction = np.array([-1, -1])
        mask = transduction != -1

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            proba=np.array([
                [0.5, 0.5],
                [0.1, 0.9],
                [0.2, 0.8],
                [0.99, 0.01],
            ])
        )

        self.assertAlmostEqual(score, expected_score, places=5)

        self.assertDictEqual(
            self.monitor.last_report.details,
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListAlmostEqual(
            self.monitor._history,
            expected_history,
            places=5,
        )

    def test_should_return_is_spike_and_score_between_0_and_1(self):
        self.monitor = StabilityMonitor()

        expected_score: float = 0.56793
        except_details: dict[str, int | float] = {
            'delta': 0.5679292060931387,
            'hard_ratio': 0.25,
            'unlabeled_count': 2,
        }
        expected_history: list[float] = [0.0, expected_score]

        transduction = np.array([-1, -1])
        mask = transduction != -1

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            proba=np.array([
                [1.0, 0.0],
                [1.0, 0.0],
            ])
        )

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            proba=np.array([
                [0.5, 0.5],
                [0.1, 0.9],
                [0.2, 0.8],
                [0.99, 0.01],
            ])
        )

        self.assertAlmostEqual(score, expected_score, places=5)

        self.assertDictEqual(
            self.monitor.last_report.details,
            except_details,
        )
        self.assertFalse(self.monitor.last_report.is_converged)
        self.assertTrue(self.monitor.last_report.is_spike)
        self.assertListAlmostEqual(
            self.monitor._history,
            expected_history,
            places=5,
        )

    def test_should_return_is_convergence_and_score_between_0_and_1(self):
        self.monitor = StabilityMonitor(patience=2, convergence=0.4)

        expected_score: float = 0.56793
        except_details: dict[str, int | float] = {
            'delta': 0.0,
            'hard_ratio': 0.25,
            'unlabeled_count': 2,
        }
        expected_history: list[float] = [expected_score, expected_score]

        transduction = np.array([-1, -1])
        mask = transduction != -1

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            proba=np.array([
                [0.5, 0.5],
                [0.1, 0.9],
                [0.2, 0.8],
                [0.99, 0.01],
            ])
        )

        score = self.monitor.check_health(
            transduction=transduction,
            labeled_mask=mask,
            proba=np.array([
                [0.5, 0.5],
                [0.1, 0.9],
                [0.2, 0.8],
                [0.99, 0.01],
            ])
        )

        self.assertAlmostEqual(score, expected_score, places=5)

        self.assertDictEqual(
            self.monitor.last_report.details,
            except_details,
        )
        self.assertTrue(self.monitor.last_report.is_converged)
        self.assertFalse(self.monitor.last_report.is_spike)
        self.assertListAlmostEqual(
            self.monitor._history,
            expected_history,
            places=5,
        )
