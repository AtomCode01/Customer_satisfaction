import logging
from typing import Optional, Tuple

import mlflow
import pandas as pd
from model.evaluation import MSE, RMSE, R2Score
from sklearn.base import RegressorMixin
from typing_extensions import Annotated
from zenml import log_metadata, step
from zenml.client import Client


def _active_tracker_name() -> Optional[str]:
    """Name of the active stack's experiment tracker, or None if there is none."""
    tracker = Client().active_stack.experiment_tracker
    return tracker.name if tracker else None


EXPERIMENT_TRACKER = _active_tracker_name()


@step(experiment_tracker=EXPERIMENT_TRACKER)
def evaluation(
    model: RegressorMixin, x_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Annotated[float, "r2_score"], Annotated[float, "rmse"]]:
    """Evaluates the model on the test set.

    Args:
        model: the trained model
        x_test: test features
        y_test: test target
    Returns:
        r2_score, rmse
    """
    try:
        prediction = model.predict(x_test)

        mse = MSE().calculate_score(y_test, prediction)
        r2_score = R2Score().calculate_score(y_test, prediction)
        rmse = RMSE().calculate_score(y_test, prediction)

        metrics = {"mse": mse, "r2_score": r2_score, "rmse": rmse}

        # Always attach the metrics to the step in ZenML ...
        log_metadata(metadata=metrics)
        # ... and also send them to MLflow when the stack has a tracker.
        if EXPERIMENT_TRACKER:
            for name, value in metrics.items():
                mlflow.log_metric(name, value)

        return r2_score, rmse
    except Exception as e:
        logging.error("Error while evaluating model: %s", e)
        raise
