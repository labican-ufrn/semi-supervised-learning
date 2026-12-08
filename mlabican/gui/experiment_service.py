import threading

from mlabican.experiment_runner import run_experiments


class ExperimentService:
    """Manage experiment execution in a background thread."""

    def start(
        self,
        parameters,
        on_progress=None,
        on_complete=None,
        on_error=None,
    ):
        """Start experiment execution in a separate thread.

        Args:
            parameters: Dictionary containing the experiment parameters.
            on_progress: Callback called with the execution progress.
            on_complete: Callback called with the experiment results.
            on_error: Callback called with the error message.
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
        parameters,
        on_progress,
        on_complete,
        on_error,
    ):
        """Execute experiments and notify the registered callbacks."""
        try:
            results = run_experiments(
                parameters,
                progress_callback=on_progress,
            )

            if on_complete is not None:
                on_complete(results)

        except Exception as exc:
            if on_error is not None:
                on_error(str(exc))
