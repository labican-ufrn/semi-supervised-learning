import numpy as np
import numpy.typing as npt
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.semi_supervised import SelfTrainingClassifier

from mlabican.label.base import LabelingStrategy
from mlabican.label.rules import RuleBasedLabelStrategy
from mlabican.monitoring.base import (
    HealthReport,
    ModelHealthMonitor,
)
from mlabican.selection.base import SelectionStrategy
from mlabican.selection.rules import Rules
from mlabican.threshold.base import ThresholdStrategy
from mlabican.threshold.classifier import Classifier
from mlabican.utils import get_logger


class FlexCon(SelfTrainingClassifier):
    """Flexible Confidence (FlexCon) semi-supervised classifier.

    Acts as an orchestrator that delegates threshold updates, instance
    selection, pseudo-labeling, and optional training health monitoring to
    injected strategy objects.

    Attributes:
        selection_strategy (SelectionStrategy): Strategy used to select
            high-confidence unlabeled instances.
        labeling_strategy (LabelingStrategy): Strategy used to assign
            pseudo-labels to selected instances.
        threshold_strategy (ThresholdStrategy): Strategy used to update the
            confidence threshold across iterations.
        health_monitor_strategy (ModelHealthMonitor | None): Optional monitor
            used to detect instability spikes or metric convergence and stop
            training early.
        health_history_ (list[HealthReport]): Chronological reports recorded
            by `health_monitor_strategy` during `fit`.
        termination_condition_ (str): Reason why the training loop ended.
    """

    def __init__(
        self,
        estimator,
        threshold_strategy: ThresholdStrategy | None = None,
        selection_strategy: SelectionStrategy | None = None,
        labeling_strategy: LabelingStrategy | None = None,
        monitor_strategy: ModelHealthMonitor | None = None,
        cr: float = 0.05,
        threshold: float = 0.95,
        max_iter: int = 100,
        verbose: bool = False,
    ):
        super().__init__(
            estimator=estimator,
            threshold=threshold,
            criterion='threshold',
            max_iter=max_iter,
            verbose=verbose,
        )
        # Logger
        self.logger = get_logger(verbose=verbose)

        # State variables
        self.cr: float = cr
        self.old_selected: list = []
        # self.transduction_: list = []
        self.classes_: list = []
        self.pred_1_it: dict = {}
        self.pred_x_it: dict = {}
        self.estimator_ = clone(self.estimator)
        self.n_iter_: int = 0

        # Just type definitions for easy syntax
        self.cl_memory: np.ndarray
        self.transduction_: npt.NDArray[np.int64]
        self.labeled_iter_: npt.NDArray[np.int64]
        self.threshold: float
        self.__init_threshold: float = threshold
        self.termination_condition_: str
        self.health_history_: list[HealthReport]

        # Dependency Injection for Strategies
        self.selection_strategy = selection_strategy or Rules()
        self.labeling_strategy = labeling_strategy or RuleBasedLabelStrategy()
        self.threshold_strategy = threshold_strategy or Classifier()
        self.health_monitor_strategy = monitor_strategy

    @property
    def init_threshold(self) -> float:
        return self.__init_threshold

    def __str__(self) -> str:
        """Return a human-readable summary of the configured FlexCon
        instance.

        Returns:
            str: Formatted summary including estimator, strategies, `cr`,
                and initial `threshold`.
        """
        return (
            f'Classifier {self.estimator}\n'
            f'Threshold Strategy: {type(self.threshold_strategy).__name__}\n'
            f'Selection Strategy: {type(self.selection_strategy).__name__}\n'
            f'Labeling Strategy: {type(self.labeling_strategy).__name__}\n'
            'Health Monitor Strategy: '
            f'{type(self.health_monitor_strategy).__name__}\n'
            f'Parameters:\n\tCR={self.cr}'
            f'\n\tInit Threshold={self.__init_threshold}'
            f'\n\tCurrent Threshold={round(self.threshold, 2)}'
        )

    def _log_iteration_stats(
        self, labeled: int, unlabeled: int, msg: str
    ) -> None:
        """Log formatted statistics for the current training iteration.

        Args:
            labeled (int): Number of instances labeled in the current
                iteration.
            unlabeled (int): Number of remaining unlabeled instances.
            msg (str): Additional diagnostic text to append to the log
                block.
        """
        monitor: str = ''
        if self.health_monitor_strategy:
            monitor = (
                f'{"-" * 20}\n'
                f'Health\n'
                f'Scores = {self.health_history_[-1].score:>10}\n'
                f'Spikes = {self.health_history_[-1].is_spike:>10}\n'
                f'Conver = {self.health_history_[-1].is_converged:>10}\n'
                f'DETAIL = {self.health_history_[-1].details}\n'
                f'{"-" * 20}\n'
            )

        table = (
            f'\n{"=" * 20}\n'
            f'ITERATION INFO\n'
            f'{"-" * 20}\n'
            f'{self.n_iter_}ª iteration\n'
            f'{monitor}'
            f'Labeled instances {labeled:>7}\n'
            f'Remain Unlabeled {unlabeled:>8}\n'
            f'Current thr{self.threshold:>15}\n'
            f'Additional Text:\n{msg}\n'
            f'{"=" * 20}'
        )
        self.logger.info(table)

    def _should_stop_from_health(
        self,
        transduction: np.ndarray,
        probabilities: np.ndarray,
        has_label: np.ndarray,
    ) -> bool:
        """
        Run the health monitor and determine whether training should
        stop.

        Args:
            transduction (np.ndarray): Predictions made by the model in
                the current iteration.
            probabilities (np.ndarray): Predicted class probabilities
                for the unlabeled instances evaluated in the current
                iteration.
            has_label (np.ndarray): Boolean mask where True indicates
                labeled or pseudo-labeled instances.

        Returns:
            bool: True if a spike or convergence was detected, False
                otherwise.
        """
        score = self.health_monitor_strategy.check_health(
            transduction=transduction,
            labeled_mask=has_label,
            probabilities=probabilities,
        )
        report = self.health_monitor_strategy.last_report

        self.health_history_.append(report)

        if report.is_spike:
            self.termination_condition_ = (
                f'Health monitor spike detected (score={score:.4f})'
            )
            self.logger.warning(
                f'Stopping at iteration {self.n_iter_}: {self.termination_condition_}'
            )
            return True

        if report.is_converged:
            self.termination_condition_ = (
                f'Health monitor converged (score={score:.4f})'
            )
            self.logger.info(
                f'Stopping at iteration {self.n_iter_}: {self.termination_condition_}'
            )
            return True

        return False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        The main training loop using the new strategy-based architecture.
        """
        self.logger.info('Start Training!')
        # 1. Initialization
        self.n_iter_ = 0
        self.termination_condition_: str = ''
        has_label = y != -1

        if self.health_monitor_strategy:
            self.health_history_ = []
            self.health_monitor_strategy.reset()

        self.transduction_ = np.copy(y)
        self.labeled_iter_ = np.full_like(y, -1)
        self.labeled_iter_[has_label] = 0
        reduce_times = 0

        self.cl_memory = np.zeros((len(X), len(np.unique(y[has_label]))))

        # 2. Main loop
        while (self.n_iter_ < self.max_iter) and not all(has_label):
            self.n_iter_ += 1

            # train
            self.estimator_.fit(X[has_label], self.transduction_[has_label])

            # Predict on unlabeled
            unlabeled = ~has_label
            prob = self.estimator_.predict_proba(X[unlabeled])
            pred = self.estimator_.predict(X[unlabeled])

            # Prepare context for strategies
            # We map local unlabeled indices back to global X indices
            unlabeled_indices = np.where(unlabeled)[0]

            if self.health_monitor_strategy:
                pred_full = self.transduction_.copy()
                pred_full[unlabeled] = pred
                prob_full = self.estimator_.predict_proba(X)

                if self._should_stop_from_health(
                    pred_full,
                    prob_full,
                    has_label,
                ):
                    break

            if self.n_iter_ == 1:
                threshold_kwargs = {
                    'init_measure': self.calc_local_measure(
                        X[self.labeled_iter_ == 0], y[self.labeled_iter_ == 0]
                    )
                }
                self.pred_1_it = self.storage_predict(
                    unlabeled_indices.tolist(),
                    np.max(prob, axis=1).tolist(),
                    pred.tolist(),
                )
                prob_1_it = prob.copy()

            strategy_kwargs = {
                'predictions': pred,
                'prob_1_it': prob_1_it,
                'prob_x_it': prob,
                'pred_1_it': self.pred_1_it,  # Populated in first iteration
                'pred_x_it': self.storage_predict(
                    unlabeled_indices.tolist(),
                    np.max(prob, axis=1).tolist(),
                    pred.tolist(),
                ),
                'cl_memory': self.cl_memory,
            }

            # 3. SELECT (Indices only)
            selected_local = self.selection_strategy.select_instances(
                probabilities=prob, threshold=self.threshold, **strategy_kwargs
            )

            if selected_local.size == 0:
                reduce_times += 1
                self.threshold = float(np.trunc(np.max(prob) * 10**2) / 10**2)
                self.logger.info(
                    f'{self.n_iter_} select 0 instances new thr = {self.threshold} - max prob = {np.max(prob)}'
                )
                # go to init for new iteration.
                continue

            # 3.1 Remap to idx
            selected_global = unlabeled_indices[selected_local].tolist()

            # 4. LABEL (Strategy handles the logic)
            pseudo_labels = self.labeling_strategy.label_instances(
                selected_global, **strategy_kwargs
            )

            # 5. Apply changes
            self.add_new_labeled(selected_global, pseudo_labels)

            # Update Memory & Fit
            self.update_memory(selected_global, pseudo_labels)
            has_label[selected_global] = True

            # 6. Update Threshold (using strategy)
            threshold_kwargs['local_measure'] = self.calc_local_measure(
                X[has_label], y[has_label]
            )
            threshold_kwargs['avg_predict_proba'] = np.average(prob, axis=1)
            threshold_kwargs['coverage'] = len(selected_global) / len(
                unlabeled_indices
            )

            self.threshold = self.threshold_strategy.update_threshold(
                self.threshold, self.cr, **threshold_kwargs
            )
            prob_1_it = np.delete(prob_1_it, selected_local, axis=0)

            if self.verbose:
                self._log_iteration_stats(
                    len(selected_global),
                    len(unlabeled_indices) - len(selected_global),
                    f'Coverage {threshold_kwargs["coverage"]}'
                    f'\nReduce thr {reduce_times} times',
                )

        self.estimator_.fit(X[has_label], self.transduction_[has_label])

        if not self.termination_condition_:
            self.termination_condition_ = (
                'Max iterations'
                if self.n_iter_ == self.max_iter
                else 'Label all instances'
            )

        self.classes_ = np.unique(y[y != -1])

        return self

    def calc_local_measure(self, X: np.ndarray, y_true: np.ndarray) -> float:
        """Compute classification accuracy of the current estimator on
        `X`.

        Args:
            X (np.ndarray): Feature matrix of evaluated instances.
            y_true (np.ndarray): Reference target labels for `X`.

        Returns:
            float: Accuracy score between 0.0 and 1.0.
        """
        y_pred = self.estimator_.predict(X)
        return accuracy_score(y_true, y_pred)

    def update_memory(
        self,
        instances: np.ndarray,
        labels: np.ndarray,
        weights: list[float] | None = None,
    ) -> None:
        """
        Accumulate class prediction weights in `cl_memory` for labeled
        instances.

        Args:
            instances (list[int] | np.ndarray): Global indices of newly
                labeled instances.
            labels (list[int] | np.ndarray): Assigned class labels for
                each instance in `instances`.
            weights (list[float] | None): Optional per-instance weights.
                Defaults to 1.0 for every instance when None.
        """
        if not weights:
            weights = [1 for _ in range(len(instances))]

        for instance, label, weight in zip(instances, labels, weights):
            self.cl_memory[instance][label] += weight

    def storage_predict(
        self, idx: list[int], confidence: list[float], classes: list[int]
    ) -> dict[int, dict[str, float]]:
        """
        Build a lookup mapping global instance indices to confidence and
        class.

        Args:
            idx (list[int]): Global indices of unlabeled instances.
            confidence (list[float]): Maximum predicted probability for
                each instance.
            classes (list[int]): Predicted class label for each instance.

        Returns:
            dict[int, dict[str, float]]: Mapping from instance index to
                a dictionary with `'confidence'` and `'classes'` keys.
        """
        memo = {}
        for i, conf, label in zip(idx, confidence, classes):
            memo[i] = {'confidence': conf, 'classes': label}
        return memo

    def add_new_labeled(
        self, selected_full: np.ndarray, pred: np.ndarray
    ) -> None:
        """Record newly assigned pseudo-labels and their iteration number.

        Args:
            selected_full (list[int] | np.ndarray): Global indices of instances
                labeled in the current iteration.
            pred (list[int] | np.ndarray): Assigned pseudo-labels for
                `selected_full`.
        """
        self.transduction_[selected_full] = pred
        self.labeled_iter_[selected_full] = self.n_iter_
