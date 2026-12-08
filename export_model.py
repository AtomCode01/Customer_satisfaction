"""Exports the latest trained model from ZenML into the `streamlit_cloud/` folder.

Run it after `python run_pipeline.py`:
    python export_model.py

It writes:
    streamlit_cloud/model.pkl           the trained model
    streamlit_cloud/requirements.txt    the exact package versions the model needs
"""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import click
import joblib
from zenml.client import Client

OUT_DIR = Path(__file__).parent / "streamlit_cloud"
BASE_PACKAGES = ["pandas", "numpy", "scikit-learn", "joblib"]


@click.command()
@click.option("--pipeline-name", default="train_pipeline", show_default=True)
def main(pipeline_name: str):
    run = Client().get_pipeline(pipeline_name).last_successful_run
    model = run.steps["train_model"].output.load()

    OUT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, OUT_DIR / "model.pkl")

    # Only list the boosting library the model actually needs.
    packages = list(BASE_PACKAGES)
    module = type(model).__module__
    for library in ("lightgbm", "xgboost"):
        if module.startswith(library):
            packages.append(library)

    lines = ["streamlit"]
    for package in packages:
        try:
            lines.append(f"{package}=={version(package)}")
        except PackageNotFoundError:
            pass
    (OUT_DIR / "requirements.txt").write_text("\n".join(lines) + "\n")

    print(f"Exported {type(model).__name__} from run '{run.name}' to {OUT_DIR}")
    print("Pinned versions written to streamlit_cloud/requirements.txt")


if __name__ == "__main__":
    main()
