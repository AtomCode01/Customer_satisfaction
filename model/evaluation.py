import logging
from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


class Evaluation(ABC):
    """Abstract class defining the strategy for evaluating model performance."""

    @abstractmethod
    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        pass


class MSE(Evaluation):
    """Mean Squared Error."""

    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        try:
            mse = float(mean_squared_error(y_true, y_pred))
            logging.info("Mean squared error: %s", mse)
            return mse
        except Exception as e:
            logging.error("Error calculating MSE: %s", e)
            raise


class R2Score(Evaluation):
    """R2 score."""

    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        try:
            r2 = float(r2_score(y_true, y_pred))
            logging.info("R2 score: %s", r2)
            return r2
        except Exception as e:
            logging.error("Error calculating R2 score: %s", e)
            raise


class RMSE(Evaluation):
    """Root Mean Squared Error."""

    def calculate_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        try:
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            logging.info("Root mean squared error: %s", rmse)
            return rmse
        except Exception as e:
            logging.error("Error calculating RMSE: %s", e)
            raise
