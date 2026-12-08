import logging
from abc import ABC, abstractmethod

import optuna
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)


class Model(ABC):
    """Abstract base class for all models."""

    @abstractmethod
    def train(self, x_train, y_train, **kwargs):
        """Trains the model on the given data and returns the fitted estimator."""

    @abstractmethod
    def optimize(self, trial, x_train, y_train, x_test, y_test) -> float:
        """Runs one Optuna trial and returns the score to maximise (R2)."""


class RandomForestModel(Model):
    def train(self, x_train, y_train, **kwargs):
        reg = RandomForestRegressor(**kwargs)
        reg.fit(x_train, y_train)
        return reg

    def optimize(self, trial, x_train, y_train, x_test, y_test):
        reg = self.train(
            x_train,
            y_train,
            n_estimators=trial.suggest_int("n_estimators", 1, 200),
            max_depth=trial.suggest_int("max_depth", 1, 20),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        )
        return reg.score(x_test, y_test)


class LightGBMModel(Model):
    def train(self, x_train, y_train, **kwargs):
        kwargs.setdefault("verbose", -1)
        reg = LGBMRegressor(**kwargs)
        reg.fit(x_train, y_train)
        return reg

    def optimize(self, trial, x_train, y_train, x_test, y_test):
        reg = self.train(
            x_train,
            y_train,
            n_estimators=trial.suggest_int("n_estimators", 1, 200),
            max_depth=trial.suggest_int("max_depth", 1, 20),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.99),
        )
        return reg.score(x_test, y_test)


class XGBoostModel(Model):
    def train(self, x_train, y_train, **kwargs):
        reg = XGBRegressor(**kwargs)
        reg.fit(x_train, y_train)
        return reg

    def optimize(self, trial, x_train, y_train, x_test, y_test):
        reg = self.train(
            x_train,
            y_train,
            n_estimators=trial.suggest_int("n_estimators", 1, 200),
            max_depth=trial.suggest_int("max_depth", 1, 30),
            learning_rate=trial.suggest_float("learning_rate", 1e-7, 10.0, log=True),
        )
        return reg.score(x_test, y_test)


class LinearRegressionModel(Model):
    def train(self, x_train, y_train, **kwargs):
        reg = LinearRegression(**kwargs)
        reg.fit(x_train, y_train)
        return reg

    # Nothing to tune for plain linear regression; just return the score.
    def optimize(self, trial, x_train, y_train, x_test, y_test):
        reg = self.train(x_train, y_train)
        return reg.score(x_test, y_test)


class HyperparameterTuner:
    """Performs hyperparameter tuning using a Model strategy and Optuna."""

    def __init__(self, model: Model, x_train, y_train, x_test, y_test):
        self.model = model
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test

    def optimize(self, n_trials: int = 100) -> dict:
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: self.model.optimize(
                trial, self.x_train, self.y_train, self.x_test, self.y_test
            ),
            n_trials=n_trials,
        )
        logging.info("Best params: %s", study.best_trial.params)
        return study.best_trial.params
