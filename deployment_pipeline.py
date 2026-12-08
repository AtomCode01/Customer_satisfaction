import json

import numpy as np
import pandas as pd
from steps.clean_data import clean_data
from steps.evaluation import evaluation
from steps.ingest_data import ingest_data
from steps.model_train import train_model
from zenml import pipeline, step
from zenml.config import DockerSettings
from zenml.constants import DEFAULT_SERVICE_START_STOP_TIMEOUT
from zenml.integrations.constants import MLFLOW
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
from zenml.integrations.mlflow.services import MLFlowDeploymentService
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step

from .utils import get_data_for_test

docker_settings = DockerSettings(required_integrations=[MLFLOW])


@step(enable_cache=False)
def dynamic_importer() -> str:
    """Gets a batch of new data (simulated by a random sample) as JSON."""
    return get_data_for_test()


@step
def deployment_trigger(accuracy: float, min_accuracy: float = 0.0) -> bool:
    """Decides if the model is good enough to deploy.

    Args:
        accuracy: the model score (R2) from the evaluation step
        min_accuracy: minimum score required to deploy
    """
    return accuracy > min_accuracy


@step(enable_cache=False)
def prediction_service_loader(
    pipeline_name: str,
    pipeline_step_name: str,
    running: bool = True,
    model_name: str = "model",
) -> MLFlowDeploymentService:
    """Gets the prediction service started by the deployment pipeline.

    Args:
        pipeline_name: name of the pipeline that deployed the MLflow prediction server
        pipeline_step_name: name of the step that deployed the MLflow prediction server
        running: when set, the step only returns a running service
        model_name: name of the deployed model
    """
    model_deployer = MLFlowModelDeployer.get_active_model_deployer()

    existing_services = model_deployer.find_model_server(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        model_name=model_name,
        running=running,
    )

    if not existing_services:
        raise RuntimeError(
            f"No MLflow prediction service deployed by the "
            f"{pipeline_step_name} step in the {pipeline_name} "
            f"pipeline for the '{model_name}' model is currently "
            f"running."
        )
    return existing_services[0]


@step
def predictor(service: MLFlowDeploymentService, data: str) -> np.ndarray:
    """Runs an inference request against the prediction service.

    Args:
        service: the deployed MLflow prediction service
        data: JSON (pandas `orient="split"`) with the feature columns
    """
    service.start(timeout=120)  # a no-op if the service is already running
    payload = json.loads(data)
    df = pd.DataFrame(payload["data"], columns=payload["columns"])
    return service.predict(df)


@pipeline(enable_cache=False, settings={"docker": docker_settings})
def continuous_deployment_pipeline(
    min_accuracy: float = 0.0,
    workers: int = 1,
    timeout: int = DEFAULT_SERVICE_START_STOP_TIMEOUT,
):
    """Trains a model and deploys it if it passes the minimum score."""
    df = ingest_data()
    x_train, x_test, y_train, y_test = clean_data(df)
    model = train_model(x_train, x_test, y_train, y_test)
    r2_score, rmse = evaluation(model, x_test, y_test)
    deployment_decision = deployment_trigger(
        accuracy=r2_score, min_accuracy=min_accuracy
    )
    mlflow_model_deployer_step(
        model=model,
        deploy_decision=deployment_decision,
        workers=workers,
        timeout=timeout,
    )


@pipeline(enable_cache=False, settings={"docker": docker_settings})
def inference_pipeline(pipeline_name: str, pipeline_step_name: str):
    """Runs a batch of new data through the deployed model."""
    batch_data = dynamic_importer()
    model_deployment_service = prediction_service_loader(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        running=False,
    )
    predictor(service=model_deployment_service, data=batch_data)
