import os
import pickle
from typing import Any, ClassVar, Tuple, Type

from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from zenml.enums import ArtifactType
from zenml.materializers.base_materializer import BaseMaterializer

DEFAULT_FILENAME = "CustomerSatisfactionEnvironment"


class cs_materializer(BaseMaterializer):
    """Pickle-based materializer for the regressors used in this project.

    ASSOCIATED_TYPES only lists the model classes. The old version also claimed
    str, np.ndarray, pd.Series and pd.DataFrame, which made importing this module
    silently replace ZenML's built-in materializers for those types everywhere.
    """

    ASSOCIATED_ARTIFACT_TYPE: ClassVar[ArtifactType] = ArtifactType.MODEL
    ASSOCIATED_TYPES: ClassVar[Tuple[Type[Any], ...]] = (
        RandomForestRegressor,
        LGBMRegressor,
        XGBRegressor,
        LinearRegression,
    )

    def load(self, data_type: Type[Any]) -> Any:
        """Loads the model from the artifact store."""
        filepath = os.path.join(self.uri, DEFAULT_FILENAME)
        with self.artifact_store.open(filepath, "rb") as fid:
            return pickle.load(fid)

    def save(self, data: Any) -> None:
        """Saves the model to the artifact store."""
        filepath = os.path.join(self.uri, DEFAULT_FILENAME)
        with self.artifact_store.open(filepath, "wb") as fid:
            pickle.dump(data, fid)
