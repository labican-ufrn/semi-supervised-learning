import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from mlabican import experiment_runner


class TestLoadDatasets(unittest.TestCase):

    def test_directory_does_not_exist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / 'datasets'

            with self.assertRaisesRegex(
                FileNotFoundError,
                'Diretório datasets não encontrado.',
            ):
                experiment_runner.load_datasets(missing_path)

    def test_directory_without_csv_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(
                FileNotFoundError,
                'Nenhum arquivo CSV encontrado em datasets.',
            ):
                experiment_runner.load_datasets(temp_dir)

    def test_load_csv_files_in_alphabetical_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)

            (directory / 'zebra.csv').touch()
            (directory / 'apple.csv').touch()
            (directory / 'banana.csv').touch()

            datasets = experiment_runner.load_datasets(directory)

            self.assertEqual(
                [path.name for path in datasets],
                ['apple.csv', 'banana.csv', 'zebra.csv'],
            )


class TestPrepareSSLData(unittest.TestCase):

    def test_separate_features_and_target(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / 'dataset.csv'

            dataset = pd.DataFrame({
                'feature_1': [1, 2, 3, 4],
                'feature_2': [5, 6, 7, 8],
                'target': [0, 1, 0, 1],
            })

            dataset.to_csv(dataset_path, index=False)

            x, y_true, y_partial = (
                experiment_runner.prepare_ssl_data(
                    dataset_path,
                    1.0,
                )
            )

            np.testing.assert_array_equal(
                x,
                dataset[['feature_1', 'feature_2']].to_numpy(),
            )

            pd.testing.assert_series_equal(
                y_true,
                dataset['target'],
            )

            pd.testing.assert_series_equal(
                y_partial,
                y_true,
            )

    def test_unlabeled_samples_are_replaced_with_minus_one(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / 'dataset.csv'

            dataset = pd.DataFrame({
                'feature': range(10),
                'target': [0, 1] * 5,
            })

            dataset.to_csv(dataset_path, index=False)

            _, y_true, y_partial = (
                experiment_runner.prepare_ssl_data(
                    dataset_path,
                    0.5,
                )
            )

            self.assertEqual(
                (y_partial == -1).sum(),
                5,
            )

            self.assertEqual(
                (y_partial != -1).sum(),
                5,
            )

            self.assertTrue(
                (y_true != -1).all(),
            )

    def test_unlabeled_samples_are_reproducible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / 'dataset.csv'

            dataset = pd.DataFrame({
                'feature': range(10),
                'target': [0, 1] * 5,
            })

            dataset.to_csv(dataset_path, index=False)

            _, _, first_result = (
                experiment_runner.prepare_ssl_data(
                    dataset_path,
                    0.5,
                )
            )

            _, _, second_result = (
                experiment_runner.prepare_ssl_data(
                    dataset_path,
                    0.5,
                )
            )

            pd.testing.assert_series_equal(
                first_result,
                second_result,
            )


class TestCreateClassifier(unittest.TestCase):

    def test_classifiers_with_random_state(self):
        classifiers = {
            'Decision Tree': DecisionTreeClassifier,
            'Random Forest': RandomForestClassifier,
            'Logistic Regression': LogisticRegression,
            'Neural Network': MLPClassifier,
        }

        for name, classifier_class in classifiers.items():
            with self.subTest(classifier=name):
                classifier = experiment_runner.create_classifier(name)

                self.assertIsInstance(classifier, classifier_class)
                self.assertEqual(classifier.random_state, 42)

    def test_classifiers_without_random_state(self):
        classifiers = {
            'KNN': KNeighborsClassifier,
            'Naive Bayes': GaussianNB,
        }

        for name, classifier_class in classifiers.items():
            with self.subTest(classifier=name):
                classifier = experiment_runner.create_classifier(name)

                self.assertIsInstance(classifier, classifier_class)
                self.assertIsNone(getattr(classifier, 'random_state', None))

    def test_unknown_classifier_raises_error(self):
        with self.assertRaises(KeyError):
            experiment_runner.create_classifier('Unknown Classifier')


class TestEvaluateClassifier(unittest.TestCase):

    @patch('mlabican.experiment_runner.FlexCon')
    def test_evaluate_binary_classification(self, mock_flexcon):
        x = np.array([
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
        ])

        y_true = pd.Series([0, 0, 1, 1])
        y_partial = pd.Series([0, -1, 1, -1])

        predictions = np.array([0, 0, 1, 1])

        probabilities = np.array([
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ])

        mock_model = mock_flexcon.return_value
        mock_model.predict.return_value = predictions
        mock_model.predict_proba.return_value = probabilities

        result = experiment_runner.evaluate_classifier(
            'KNN',
            KNeighborsClassifier(),
            x,
            y_true,
            y_partial,
            'dataset.csv',
            0.7,
            0.5,
        )

        self.assertEqual(result['dataset'], 'dataset.csv')
        self.assertEqual(result['classifier'], 'KNN')
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['f1'], 1.0)
        self.assertAlmostEqual(result['auc'], 1.0)
        self.assertGreaterEqual(result['execution_time'], 0)

        mock_model.fit.assert_called_once_with(x, y_partial)
        mock_model.predict.assert_called_once_with(x)
        mock_model.predict_proba.assert_called_once_with(x)

    @patch('mlabican.experiment_runner.FlexCon')
    def test_evaluate_multiclass_classification(self, mock_flexcon):
        x = np.array([
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 7],
        ])

        y_true = pd.Series([0, 0, 1, 1, 2, 2])
        y_partial = pd.Series([0, -1, 1, -1, 2, -1])

        predictions = np.array([0, 0, 1, 1, 2, 2])

        probabilities = np.array([
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.05, 0.9, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
            [0.1, 0.1, 0.8],
        ])

        mock_model = mock_flexcon.return_value
        mock_model.predict.return_value = predictions
        mock_model.predict_proba.return_value = probabilities

        result = experiment_runner.evaluate_classifier(
            'KNN',
            KNeighborsClassifier(),
            x,
            y_true,
            y_partial,
            'multiclass.csv',
            0.7,
            0.5,
        )

        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['f1'], 1.0)
        self.assertAlmostEqual(result['auc'], 1.0)

    @patch('mlabican.experiment_runner.FlexCon')
    def test_flexcon_receives_correct_parameters(self, mock_flexcon):
        x = np.array([[1], [2], [3], [4]])
        y_true = pd.Series([0, 0, 1, 1])
        y_partial = pd.Series([0, -1, 1, -1])

        mock_model = mock_flexcon.return_value
        mock_model.predict.return_value = np.array([0, 0, 1, 1])
        mock_model.predict_proba.return_value = np.array([
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ])

        classifier = KNeighborsClassifier()

        experiment_runner.evaluate_classifier(
            'KNN',
            classifier,
            x,
            y_true,
            y_partial,
            'dataset.csv',
            0.75,
            0.4,
        )

        mock_flexcon.assert_called_once_with(
            estimator=classifier,
            threshold=0.75,
            cr=0.4,
            verbose=False,
        )


class TestRunExperiments(unittest.TestCase):

    @patch('mlabican.experiment_runner.evaluate_classifier')
    @patch('mlabican.experiment_runner.create_classifier')
    @patch('mlabican.experiment_runner.prepare_ssl_data')
    @patch('mlabican.experiment_runner.load_datasets')
    def test_run_experiments_returns_results(
        self,
        mock_load_datasets,
        mock_prepare_data,
        mock_create_classifier,
        mock_evaluate,
    ):
        datasets = [
            Path('dataset_a.csv'),
            Path('dataset_b.csv'),
        ]

        mock_load_datasets.return_value = datasets

        x = np.array([[1], [2]])
        y_true = pd.Series([0, 1])
        y_partial = pd.Series([0, -1])

        mock_prepare_data.return_value = (
            x,
            y_true,
            y_partial,
        )

        mock_create_classifier.return_value = KNeighborsClassifier()

        mock_evaluate.side_effect = [
            {'dataset': 'dataset_a.csv', 'classifier': 'KNN'},
            {'dataset': 'dataset_b.csv', 'classifier': 'KNN'},
        ]

        parameters = {
            'labeled_percentage': 50,
            'threshold': 0.7,
            'cr': 0.5,
            'classifiers': ['KNN'],
        }

        results = experiment_runner.run_experiments(parameters)

        self.assertEqual(len(results), 2)

        self.assertEqual(
            results[0]['dataset'],
            'dataset_a.csv',
        )

        self.assertEqual(
            results[1]['dataset'],
            'dataset_b.csv',
        )

        self.assertEqual(mock_prepare_data.call_count, 2)
        self.assertEqual(mock_create_classifier.call_count, 2)
        self.assertEqual(mock_evaluate.call_count, 2)

        mock_prepare_data.assert_called_with(
            datasets[1],
            0.5,
        )

    @patch('mlabican.experiment_runner.evaluate_classifier')
    @patch('mlabican.experiment_runner.create_classifier')
    @patch('mlabican.experiment_runner.prepare_ssl_data')
    @patch('mlabican.experiment_runner.load_datasets')
    def test_progress_callback_is_updated(
        self,
        mock_load_datasets,
        mock_prepare_data,
        mock_create_classifier,
        mock_evaluate,
    ):
        mock_load_datasets.return_value = [
            Path('dataset_a.csv'),
            Path('dataset_b.csv'),
        ]

        mock_prepare_data.return_value = (
            np.array([[1], [2]]),
            pd.Series([0, 1]),
            pd.Series([0, -1]),
        )

        mock_create_classifier.return_value = KNeighborsClassifier()
        mock_evaluate.return_value = {'accuracy': 1.0}

        progress_callback = MagicMock()

        parameters = {
            'labeled_percentage': 50,
            'threshold': 0.7,
            'cr': 0.5,
            'classifiers': ['KNN'],
        }

        experiment_runner.run_experiments(
            parameters,
            progress_callback=progress_callback,
        )

        self.assertEqual(
            [call.args[0] for call in progress_callback.call_args_list],
            [0.5, 1.0],
        )

    @patch('mlabican.experiment_runner.load_datasets')
    def test_progress_callback_is_optional(self, mock_load_datasets):
        mock_load_datasets.return_value = []

        parameters = {
            'labeled_percentage': 50,
            'threshold': 0.7,
            'cr': 0.5,
            'classifiers': [],
        }

        results = experiment_runner.run_experiments(parameters)

        self.assertEqual(results, [])
