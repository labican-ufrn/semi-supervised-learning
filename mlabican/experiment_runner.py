import time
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

CLASSIFIERS = {
    'KNN': KNeighborsClassifier,
    'Naive Bayes': GaussianNB,
    'Decision Tree': DecisionTreeClassifier,
    'Random Forest': RandomForestClassifier,
    'Logistic Regression': LogisticRegression,
    'Neural Network': MLPClassifier,
}


def load_datasets(base_path='./datasets'):
    datasets_path = Path(base_path)

    if not datasets_path.exists():
        raise FileNotFoundError('Diretório datasets não encontrado.')

    datasets = sorted(datasets_path.glob('*.csv'))

    if not datasets:
        raise FileNotFoundError('Nenhum arquivo CSV encontrado em datasets.')

    return datasets


def prepare_ssl_data(dataset_path, labeled_percentage):
    dataset = pd.read_csv(dataset_path)

    x = dataset.iloc[:, :-1]
    y_true = dataset.iloc[:, -1]

    x_array = x.to_numpy()

    y_partial = y_true.copy()

    unlabeled_indices = y_partial.sample(
        frac=1 - labeled_percentage,
        random_state=42,
    ).index

    y_partial.loc[unlabeled_indices] = -1

    return x_array, y_true, y_partial


def create_classifier(classifier_name):
    classifier_class = CLASSIFIERS[classifier_name]

    if classifier_name in {
        'Decision Tree',
        'Random Forest',
        'Logistic Regression',
        'Neural Network',
    }:
        return classifier_class(random_state=42)

    return classifier_class()


def evaluate_classifier(
    classifier_name,
    classifier,
    x,
    y_true,
    y_partial,
    dataset_name,
    threshold,
    cr,
):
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

    return {
        'dataset': dataset_name,
        'classifier': classifier_name,
        'accuracy': accuracy,
        'f1': f1,
        'auc': auc,
        'execution_time': elapsed_time,
    }


def run_experiments(parameters: dict, progress_callback=None):
    labeled_percentage = parameters['labeled_percentage'] / 100
    threshold = parameters['threshold']
    cr = parameters['cr']
    classifiers = parameters['classifiers']

    datasets = load_datasets()

    results = []
    total_datasets = len(datasets)

    for completed_datasets, dataset_path in enumerate(datasets, start=1):
        x, y_true, y_partial = prepare_ssl_data(
            dataset_path,
            labeled_percentage,
        )

        for classifier_name in classifiers:
            classifier = create_classifier(classifier_name)

            result = evaluate_classifier(
                classifier_name,
                classifier,
                x,
                y_true,
                y_partial,
                dataset_path.name,
                threshold,
                cr,
            )

            results.append(result)

        if progress_callback is not None:
            progress_callback(completed_datasets / total_datasets)

    return results
