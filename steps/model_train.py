import logging
from typing import Optional

import mlflow
import pandas as pd
from model.model_dev import (
    HyperparameterTuner,
    LightGBMModel,
    LinearRegressionModel,
    RandomForestModel,
    XGBoostModel,
)
from sklearn.base import RegressorMixin
from zenml import step
from zenml.client import Client


def _active_tracker_name() -> Optional[str]:
    """Name of the active stack's experiment tracker, or None if there is none.

    The old code read `experiment_tracker.name` directly at import time, which
    crashed on any stack without an experiment tracker.
    """
    tracker = Client().active_stack.experiment_tracker
    return tracker.name if tracker else None


EXPERIMENT_TRACKER = _active_tracker_name()

MODELS = {
    "lightgbm": (LightGBMModel, mlflow.lightgbm),
    "randomforest": (RandomForestModel, mlflow.sklearn),
    "xgboost": (XGBoostModel, mlflow.xgboost),
    "linear_regression": (LinearRegressionModel, mlflow.sklearn),
}


@step(experiment_tracker=EXPERIMENT_TRACKER)
def train_model(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str = "lightgbm",
    fine_tuning: bool = False,
    n_trials: int = 100,
) -> RegressorMixin:
    """Trains a model on the cleaned data.

    Args:
        x_train, x_test, y_train, y_test: the split data
        model_name: one of lightgbm, randomforest, xgboost, linear_regression
        fine_tuning: run an Optuna hyperparameter search before the final fit
        n_trials: number of Optuna trials when fine_tuning is on
    Returns:
        the trained model
    """
    try:
        if model_name not in MODELS:
            raise ValueError(
                f"Model name '{model_name}' not supported. Choose from {list(MODELS)}."
            )
        model_class, mlflow_flavor = MODELS[model_name]

        # Only autolog when the stack has an MLflow experiment tracker.
        if EXPERIMENT_TRACKER:
            mlflow_flavor.autolog()

        model = model_class()
        if fine_tuning:
            tuner = HyperparameterTuner(model, x_train, y_train, x_test, y_test)
            best_params = tuner.optimize(n_trials=n_trials)
            return model.train(x_train, y_train, **best_params)
        return model.train(x_train, y_train)
    except Exception as e:
        logging.error("Error while training model: %s", e)
        raise
