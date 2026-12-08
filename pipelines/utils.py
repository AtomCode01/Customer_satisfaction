import logging

import pandas as pd
from model.data_cleaning import DataCleaning, DataPreprocessStrategy
from steps.ingest_data import DEFAULT_DATA_PATH


def get_data_for_test(n_samples: int = 100) -> str:
    """Returns a random sample of cleaned data (without the target) as JSON.

    Used by the inference pipeline to simulate a batch of new data.
    """
    try:
        df = pd.read_csv(DEFAULT_DATA_PATH).sample(n=n_samples)
        df = DataCleaning(df, DataPreprocessStrategy()).handle_data()
        df = df.drop(columns=["review_score"])
        return df.to_json(orient="split")
    except Exception as e:
        logging.error(e)
        raise
