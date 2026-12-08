import logging
from typing import Tuple

import pandas as pd
from model.data_cleaning import (
    DataCleaning,
    DataDivideStrategy,
    DataPreprocessStrategy,
)
from typing_extensions import Annotated
from zenml import step


@step
def clean_data(
    data: pd.DataFrame,
) -> Tuple[
    Annotated[pd.DataFrame, "x_train"],
    Annotated[pd.DataFrame, "x_test"],
    Annotated[pd.Series, "y_train"],
    Annotated[pd.Series, "y_test"],
]:
    """Preprocesses the data and divides it into train and test sets.

    Args:
        data: raw data
    Returns:
        x_train, x_test, y_train, y_test
    """
    try:
        preprocessed = DataCleaning(data, DataPreprocessStrategy()).handle_data()
        x_train, x_test, y_train, y_test = DataCleaning(
            preprocessed, DataDivideStrategy()
        ).handle_data()
        logging.info("Data cleaning complete")
        return x_train, x_test, y_train, y_test
    except Exception as e:
        logging.error("Error while cleaning data: %s", e)
        raise
