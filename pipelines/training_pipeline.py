from steps.clean_data import clean_data
from steps.evaluation import evaluation
from steps.ingest_data import DEFAULT_DATA_PATH, ingest_data
from steps.model_train import train_model
from zenml import pipeline
from zenml.config import DockerSettings
from zenml.integrations.constants import MLFLOW

docker_settings = DockerSettings(required_integrations=[MLFLOW])


@pipeline(enable_cache=False, settings={"docker": docker_settings})
def train_pipeline(
    data_path: str = DEFAULT_DATA_PATH,
    model_name: str = "lightgbm",
    fine_tuning: bool = False,
):
    """Ingests data, cleans it, trains a model and evaluates it.

    Args:
        data_path: path to the CSV dataset
        model_name: lightgbm, randomforest, xgboost or linear_regression
        fine_tuning: run an Optuna hyperparameter search before the final fit
    Returns:
        r2_score and rmse of the trained model on the test set
    """
    df = ingest_data(data_path=data_path)
    x_train, x_test, y_train, y_test = clean_data(df)
    model = train_model(
        x_train,
        x_test,
        y_train,
        y_test,
        model_name=model_name,
        fine_tuning=fine_tuning,
    )
    r2_score, rmse = evaluation(model, x_test, y_test)
    return r2_score, rmse
