import unittest
from unittest.mock import Mock, patch

from mlabican.gui.parameter_form import ParameterForm
from mlabican.gui.theme import ThemeColor


class TestParameterForm(unittest.TestCase):
    def setUp(self):
        """Initialize the ParameterForm hidden in the background."""
        self.app = ParameterForm()
        self.app.withdraw()
        self.app.update()

    def tearDown(self):
        """Clean up pending callbacks before destroying the window."""
        if self.app:
            try:
                for callback in self.app.tk.call('after', 'info'):
                    self.app.after_cancel(callback)

                self.app.destroy()
            except Exception:
                pass

    def test_initial_ui_state(self):
        """Verify window title, default inputs, and unchecked classifiers."""
        self.assertEqual(
            self.app.title(), 'FlexCon - Configuração de Experimento'
        )
        self.assertEqual(self.app.entry_percentage.get(), '')
        self.assertEqual(self.app.entry_threshold.get(), '')
        self.assertEqual(self.app.entry_cr.get(), '')
        self.assertEqual(self.app.status_label.cget('text'), '')

        expected_classifiers = [
            'KNN',
            'Naive Bayes',
            'Decision Tree',
            'Random Forest',
            'Logistic Regression',
            'Neural Network',
        ]

        self.assertEqual(
            list(self.app.classifiers_vars.keys()), expected_classifiers
        )

        for var in self.app.classifiers_vars.values():
            self.assertFalse(var.get())

    @patch('mlabican.gui.parameter_form.validate_parameters')
    def test_collect_parameters_success(self, mock_validate):
        """Verify valid inputs start execution through ExperimentService."""
        expected_params = {
            'labeled_percentage': 50.0,
            'threshold': 0.7,
            'cr': 0.3,
            'classifiers': ['KNN', 'Random Forest'],
        }

        mock_validate.return_value = {'parameters': expected_params}

        self.app.entry_percentage.insert(0, '50')
        self.app.entry_threshold.insert(0, '0.7')
        self.app.entry_cr.insert(0, '0.3')
        self.app.classifiers_vars['KNN'].set(True)
        self.app.classifiers_vars['Random Forest'].set(True)

        with patch.object(
            self.app.experiment_service,
            'start',
        ) as mock_start:
            self.app.collect_parameters()

        mock_validate.assert_called_once_with(
            '50', '0.7', '0.3', ['KNN', 'Random Forest']
        )

        self.assertEqual(self.app.parameters, expected_params)

        self.assertEqual(
            self.app.status_label.cget('text'),
            'Executando experimentos...',
        )

        self.assertEqual(
            self.app.status_label.cget('text_color'),
            ThemeColor.SUCCESS.value,
        )

        self.assertEqual(self.app.progress_bar.get(), 0)

        self.assertEqual(
            self.app.button_confirm.cget('state'),
            'disabled',
        )

        self.assertEqual(
            self.app.button_confirm.cget('text'),
            'Executando...',
        )

        mock_start.assert_called_once()

        call_kwargs = mock_start.call_args.kwargs

        self.assertEqual(
            call_kwargs['parameters'],
            expected_params,
        )

        self.assertTrue(callable(call_kwargs['on_progress']))
        self.assertTrue(callable(call_kwargs['on_complete']))
        self.assertTrue(callable(call_kwargs['on_error']))

    @patch('mlabican.gui.parameter_form.validate_parameters')
    def test_collect_parameters_displays_validation_errors(
        self, mock_validate
    ):
        """Verify all field error labels update when validation fails."""
        mock_validate.return_value = {
            'errors': {
                'labeled_percentage': 'Percentual inválido',
                'threshold': 'Threshold deve estar entre 0 e 1',
                'cr': 'CR obrigatório',
                'classifiers': 'Selecione ao menos um classificador',
            }
        }

        with patch.object(
            self.app.experiment_service,
            'start',
        ) as mock_start:
            self.app.collect_parameters()

        self.assertEqual(
            self.app.percentage_error_label.cget('text'),
            'Percentual inválido',
        )

        self.assertEqual(
            self.app.threshold_error_label.cget('text'),
            'Threshold deve estar entre 0 e 1',
        )

        self.assertEqual(
            self.app.cr_error_label.cget('text'),
            'CR obrigatório',
        )

        self.assertEqual(
            self.app.classifiers_error_label.cget('text'),
            'Selecione ao menos um classificador',
        )

        self.assertEqual(self.app.status_label.cget('text'), '')
        self.assertFalse(hasattr(self.app, 'parameters'))

        mock_start.assert_not_called()

    @patch('mlabican.gui.parameter_form.validate_parameters')
    def test_previous_errors_clear_on_resubmit(self, mock_validate):
        """Verify old error messages are cleared after successful validation."""
        mock_validate.return_value = {
            'errors': {'labeled_percentage': 'Erro antigo'}
        }

        with patch.object(
            self.app.experiment_service,
            'start',
        ) as mock_start:
            self.app.collect_parameters()

            self.assertEqual(
                self.app.percentage_error_label.cget('text'),
                'Erro antigo',
            )

            mock_validate.return_value = {
                'parameters': {'labeled_percentage': 20}
            }

            self.app.collect_parameters()

        self.assertEqual(
            self.app.percentage_error_label.cget('text'),
            '',
        )

        self.assertEqual(
            self.app.status_label.cget('text'),
            'Executando experimentos...',
        )

        mock_start.assert_called_once()

    def test_update_progress(self):
        """Verify progress bar updates with the received progress value."""
        self.app.update_progress(0.5)

        self.assertEqual(self.app.progress_bar.get(), 0.5)

    def test_finish_experiments(self):
        """Verify successful experiment completion updates the interface."""
        results = [{'accuracy': 0.9}, {'accuracy': 0.95}]

        self.app.finish_experiments(results)
        self.app.update()

        self.assertEqual(self.app.progress_bar.get(), 1)

        self.assertEqual(
            self.app.status_label.cget('text'),
            'Experimentos concluídos com sucesso! '
            '2 resultados gerados.',
        )

        self.assertEqual(
            self.app.button_confirm.cget('state'),
            'normal',
        )

        self.assertEqual(
            self.app.button_confirm.cget('text'),
            'Confirmar parâmetros',
        )

    def test_show_error(self):
        """Verify execution errors are displayed and the button is restored."""
        self.app.show_error('Erro de teste')
        self.app.update()

        self.assertEqual(
            self.app.status_label.cget('text'),
            'Erro durante a execução: Erro de teste',
        )

        self.assertEqual(
            self.app.status_label.cget('text_color'),
            ThemeColor.DANGER.value,
        )

        self.assertEqual(
            self.app.button_confirm.cget('state'),
            'normal',
        )

    def test_run_on_ui_thread(self):
        """Verify callbacks are scheduled on the UI thread with the correct arguments."""
        form = ParameterForm.__new__(ParameterForm)
        form.after = Mock()

        callback = Mock()

        form._run_on_ui_thread(callback, "teste")

        form.after.assert_called_once()

        delay, scheduled_callback = form.after.call_args.args

        self.assertEqual(delay, 0)

        scheduled_callback()

        callback.assert_called_once_with("teste")
