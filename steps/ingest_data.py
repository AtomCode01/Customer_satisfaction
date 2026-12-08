import logging
from pathlib import Path

import pandas as pd
from zenml import step

# Resolve the default path from the project root, so the step works no matter
# which directory the pipeline is started from.
DEFAULT_DATA_PATH = str(
    Path(__file__).resolve().parents[1] / "data" / "olist_customers_dataset.csv"
)


class IngestData:
    """Ingests data from a CSV file and returns a DataFrame."""

    def __init__(self, data_path: str) -> None:
        self.data_path = data_path

    def get_data(self) -> pd.DataFrame:
        logging.info("Ingesting data from %s", self.data_path)
        return pd.read_csv(self.data_path)


@step
def ingest_data(data_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Reads the dataset.

    Args:
        data_path: path to the CSV file (defaults to data/olist_customers_dataset.csv)
    Returns:
        df: the raw data
    """
    try:
        return IngestData(data_path).get_data()
    except Exception as e:
        logging.error("Error while ingesting data: %s", e)
        raise
