import logging
from abc import ABC, abstractmethod
from typing import Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DROP_DATE_COLUMNS = [
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "order_purchase_timestamp",
]
MEDIAN_FILL_COLUMNS = [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]


class DataStrategy(ABC):
    """Abstract class defining the strategy for handling data."""

    @abstractmethod
    def handle_data(
        self, data: pd.DataFrame
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
        pass


class DataPreprocessStrategy(DataStrategy):
    """Removes unneeded columns, fills missing values and keeps numeric columns."""

    def handle_data(self, data: pd.DataFrame) -> pd.DataFrame:
        try:
            data = data.drop(columns=DROP_DATE_COLUMNS)

            # Assign back instead of `fillna(..., inplace=True)`: inplace fills on a
            # column selection do not work with pandas 3 (copy-on-write).
            for col in MEDIAN_FILL_COLUMNS:
                data[col] = data[col].fillna(data[col].median())
            data["review_comment_message"] = data["review_comment_message"].fillna(
                "No review"
            )

            data = data.select_dtypes(include=[np.number])
            data = data.drop(columns=["customer_zip_code_prefix", "order_item_id"])
            return data
        except Exception as e:
            logging.error(e)
            raise e


class DataDivideStrategy(DataStrategy):
    """Divides the data into train and test sets."""

    def handle_data(
        self, data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        try:
            X = data.drop(columns=["review_score"])
            y = data["review_score"]
            return train_test_split(X, y, test_size=0.2, random_state=42)
        except Exception as e:
            logging.error(e)
            raise e


class DataCleaning:
    """Applies a given DataStrategy to a DataFrame."""

    def __init__(self, data: pd.DataFrame, strategy: DataStrategy) -> None:
        self.df = data
        self.strategy = strategy

    def handle_data(self):
        return self.strategy.handle_data(self.df)
