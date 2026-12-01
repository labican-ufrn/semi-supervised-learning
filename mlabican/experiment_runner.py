import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from mlabican.flexcon import FlexCon

warnings.filterwarnings(
    'ignore',
    message='X has feature names, but FlexCon was fitted without feature names',
)
warnings.filterwarnings(
    'ignore',
    message='X does not have valid feature names',
)

CLASSIFIERS = {
    'KNN': KNeighborsClassifier,
    'Naive Bayes': GaussianNB,
    'Decision Tree': DecisionTreeClassifier,
    'Random Forest': RandomForestClassifier,
    'Logistic Regression': LogisticRegression,
    'Neural Network': MLPClassifier,
}


def run_experiments(parameters: dict, progress_callback=None):
    labeled_percentage = parameters['labeled_percentage'] / 100
    threshold = parameters['threshold']
    cr = parameters['cr']
    classifiers = parameters['classifiers']

    datasets_path = Path('./datasets')

    if not datasets_path.exists():
        raise FileNotFoundError('Diretório datasets não encontrado.')

    datasets = sorted(datasets_path.glob('*.csv'))

    if not datasets:
        raise FileNotFoundError('Nenhum arquivo CSV encontrado em datasets.')

    total_datasets = len(datasets)

    results = []
    completed_datasets = 0

    for dataset_path in datasets:
        dataset = pd.read_csv(dataset_path)

        x = dataset.iloc[:, :-1]
        y_true = dataset.iloc[:, -1]

        y_partial = y_true.copy()

        unlabeled_indices = y_partial.sample(
            frac=1 - labeled_percentage,
            random_state=42,
        ).index

        y_partial.loc[unlabeled_indices] = -1

        for classifier_name in classifiers:
            classifier_class = CLASSIFIERS[classifier_name]

            if classifier_name in {
                'Decision Tree',
                'Random Forest',
                'Logistic Regression',
                'Neural Network',
            }:
                classifier = classifier_class(random_state=42)
            else:
                classifier = classifier_class()

            model = FlexCon(
                estimator=classifier,
                threshold=threshold,
                cr=cr,
                verbose=False,
            )

            start_time = time.time()

            model.fit(x, y_partial)

            predictions = model.predict(x)
            probabilities = model.predict_proba(x)

            accuracy = accuracy_score(y_true, predictions)
            f1 = f1_score(y_true, predictions, average='macro')

            if len(np.unique(y_true)) == 2:
                auc = roc_auc_score(y_true, probabilities[:, 1])
            else:
                auc = roc_auc_score(
                    y_true,
                    probabilities,
                    multi_class='ovr',
                )

            elapsed_time = time.time() - start_time

            results.append(
                {
                    'dataset': dataset_path.name,
                    'classifier': classifier_name,
                    'accuracy': accuracy,
                    'f1': f1,
                    'auc': auc,
                    'execution_time': elapsed_time,
                }
            )

        completed_datasets += 1

        if progress_callback is not None:
            progress_callback(completed_datasets / total_datasets)

    return results
