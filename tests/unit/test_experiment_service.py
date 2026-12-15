import unittest
from unittest.mock import MagicMock, patch

from mlabican.gui.experiment_service import ExperimentService


class TestExperimentService(unittest.TestCase):

    def setUp(self):
        """Initialize the experiment service."""
        self.service = ExperimentService()

        self.parameters = {
            'labeled_percentage': 50,
            'threshold': 0.7,
            'cr': 0.5,
            'classifiers': ['KNN'],
        }

    @patch('mlabican.gui.experiment_service.threading.Thread')
    def test_start_creates_and_starts_thread(self, mock_thread):
        """Verify execution starts in a background thread."""
        self.service.start(self.parameters)

        mock_thread.assert_called_once_with(
            target=self.service._execute,
            args=(
                self.parameters,
                None,
                None,
                None,
            ),
            daemon=True,
        )

        mock_thread.return_value.start.assert_called_once()

    @patch('mlabican.gui.experiment_service.run_experiments')
    def test_execute_experiments_success(self, mock_run):
        """Verify successful execution calls the completion callback."""
        results = [{'accuracy': 0.9}, {'accuracy': 0.95}]
        mock_run.return_value = results

        on_complete = MagicMock()

        self.service._execute(
            self.parameters,
            None,
            on_complete,
            None,
        )

        mock_run.assert_called_once_with(
            self.parameters,
            progress_callback=None,
        )

        on_complete.assert_called_once_with(results)

    @patch('mlabican.gui.experiment_service.run_experiments')
    def test_execute_experiments_error(self, mock_run):
        """Verify execution errors are forwarded to the error callback."""
        mock_run.side_effect = RuntimeError('Falha no experimento')

        on_complete = MagicMock()
        on_error = MagicMock()

        self.service._execute(
            self.parameters,
            None,
            on_complete,
            on_error,
        )

        on_complete.assert_not_called()
        on_error.assert_called_once_with(
            "Ocorreu um erro inesperado durante o experimento."
        )

    @patch('mlabican.gui.experiment_service.run_experiments')
    def test_progress_callback(self, mock_run):
        """Verify execution progress is forwarded to the callback."""
        on_progress = MagicMock()

        def run_with_progress(parameters, progress_callback):
            progress_callback(0.5)
            progress_callback(1.0)
            return []

        mock_run.side_effect = run_with_progress

        self.service._execute(
            self.parameters,
            on_progress,
            None,
            None,
        )

        self.assertEqual(
            [call.args[0] for call in on_progress.call_args_list],
            [0.5, 1.0],
        )

    @patch('mlabican.gui.experiment_service.run_experiments')
    def test_execute_without_callbacks(self, mock_run):
        """Verify execution works without optional callbacks."""
        mock_run.return_value = []

        self.service._execute(
            self.parameters,
            None,
            None,
            None,
        )

        mock_run.assert_called_once_with(
            self.parameters,
            progress_callback=None,
        )

    @patch('mlabican.gui.experiment_service.run_experiments')
    def test_execute_with_progress_and_completion_callbacks(self, mock_run):
        """Verify progress and completion callbacks work together."""
        results = [{'accuracy': 0.9}]

        on_progress = MagicMock()
        on_complete = MagicMock()

        def run_with_progress(parameters, progress_callback):
            progress_callback(0.5)
            return results

        mock_run.side_effect = run_with_progress

        self.service._execute(
            self.parameters,
            on_progress,
            on_complete,
            None,
        )

        on_progress.assert_called_once_with(0.5)
        on_complete.assert_called_once_with(results)
