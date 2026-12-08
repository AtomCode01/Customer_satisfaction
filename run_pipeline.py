import click
from pipelines.training_pipeline import train_pipeline
from steps.ingest_data import DEFAULT_DATA_PATH
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri


@click.command()
@click.option(
    "--model-name",
    type=click.Choice(["lightgbm", "randomforest", "xgboost", "linear_regression"]),
    default="lightgbm",
    help="Model to train.",
)
@click.option(
    "--fine-tuning",
    is_flag=True,
    help="Run an Optuna hyperparameter search before the final fit.",
)
@click.option(
    "--data-path",
    default=DEFAULT_DATA_PATH,
    show_default=True,
    help="Path to the CSV dataset.",
)
def main(model_name: str, fine_tuning: bool, data_path: str):
    """Runs the training pipeline."""
    train_pipeline(
        data_path=data_path,
        model_name=model_name,
        fine_tuning=fine_tuning,
    )

    try:
        tracking_uri = get_tracking_uri()
    except ValueError:
        print("\nThe active stack has no MLflow experiment tracker, so no runs were logged to MLflow.")
        return

    print(
        "\nNow run\n"
        f"    mlflow ui --backend-store-uri '{tracking_uri}'\n"
        "to inspect your experiment runs within the MLflow UI.\n"
        "You can find your runs tracked within the `train_pipeline` experiment, "
        "where you can compare two or more runs."
    )


if __name__ == "__main__":
    main()
