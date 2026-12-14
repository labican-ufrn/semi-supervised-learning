import logging
import threading
from collections.abc import Callable

from mlabican.experiment_runner import run_experiments

logger = logging.getLogger(__name__)


class ExperimentService:
    """Manage experiment execution in a background thread."""

    def start(
        self,
        parameters: dict[str, int | float | list[str]],
        on_progress: Callable[[float], None] | None = None,
        on_complete: Callable[[dict], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        """Start experiment execution in a separate thread.

        Args:
            parameters: Dictionary containing the experiment parameters.
            on_progress: Callback called with the execution progress.
            on_complete: Callback called with the experiment results.
            on_error: Callback called with the error message.

        Example:
            parameters = {
                'labeled_percentage': 20,
                'threshold': 0.9,
                'cr': 0.05,
                'classifiers': ['Naive Bayes'],
            }
            service.start(parameters)
        """
        thread = threading.Thread(
            target=self._execute,
            args=(
                parameters,
                on_progress,
                on_complete,
                on_error,
            ),
            daemon=True,
        )

        thread.start()

    def _execute(
        self,
        parameters: dict[str, int | float | list[str]],
        on_progress: Callable[[float], None] | None,
        on_complete: Callable[[dict], None] | None,
        on_error: Callable[[str], None] | None,
    ) -> None:
        """Execute experiments and notify the registered callbacks."""
        try:
            results = run_experiments(
                parameters,
                progress_callback=on_progress,
            )

            if on_complete is not None:
                on_complete(results)

        except FileNotFoundError as exc:
            if on_error is not None:
                on_error(str(exc))

        except KeyError:
            on_error('Configuração inválida do experimento.')

        except Exception:
            logger.exception(
                'Erro inesperado durante a execução do experimento'
            )

            if on_error is not None:
                on_error('Ocorreu um erro inesperado durante o experimento.')
