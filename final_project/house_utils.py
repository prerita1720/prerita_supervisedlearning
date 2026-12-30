"""Custom preprocessing used by the notebook and by house_price_model.pkl.
Keep this file next to the .pkl, otherwise joblib.load() cannot rebuild the pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler, TargetEncoder)

ORDINAL_COLS = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond"]
QUALITY_ORDER = ["None", "Po", "Fa", "TA", "Gd", "Ex"]          # encoded as 0..5
NONE_COLS = ["Alley", "MasVnrType", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
             "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish", "GarageQual",
             "GarageCond", "PoolQC", "Fence", "MiscFeature"]
ZERO_COLS = ["MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
             "BsmtFullBath", "BsmtHalfBath", "GarageArea", "GarageCars"]
BINARY_COLS = ["HasGarage", "HasPool"]


class HouseCleaner(BaseEstimator, TransformerMixin):
    """Fills missing values, drops >80%-missing columns and adds engineered features.
    Everything is learned from the data passed to fit() only (no test-set leakage)."""

    def fit(self, X, y=None):
        missing = X.isna().mean()
        self.drop_cols_ = missing[missing > 0.80].index.tolist() + ["Id"]
        self.medians_ = X.select_dtypes(include="number").median()
        cats = X.select_dtypes(exclude="number")
        self.modes_ = cats.mode().iloc[0]
        return self

    def transform(self, X):
        X = X.copy()
        for c in NONE_COLS:
            X[c] = X[c].astype(object).fillna("None")
        X[ZERO_COLS] = X[ZERO_COLS].fillna(0)
        X = X.fillna(self.medians_.to_dict())
        for c, value in self.modes_.items():
            X[c] = X[c].astype(object).fillna(value)

        X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
        X["HouseAge"] = (X["YrSold"] - X["YearBuilt"]).clip(lower=0)
        X["RemodAge"] = (X["YrSold"] - X["YearRemodAdd"]).clip(lower=0)
        X["HasGarage"] = (X["GarageArea"] > 0).astype(int)
        X["HasPool"] = (X["PoolArea"] > 0).astype(int)
        X["MSSubClass"] = X["MSSubClass"].astype(str)     # a code, not a quantity
        return X.drop(columns=self.drop_cols_, errors="ignore")


class SkewLog(BaseEstimator, TransformerMixin):
    """log1p on columns whose training skewness exceeds the threshold."""

    def __init__(self, threshold=0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        skew = X.skew()
        self.skewed_cols_ = skew[skew > self.threshold].index.tolist()
        return self

    def transform(self, X):
        X = X.copy().astype(float)
        X[self.skewed_cols_] = np.log1p(X[self.skewed_cols_])
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def numeric_cols(X):
    return [c for c in X.select_dtypes(include="number").columns
            if c not in ORDINAL_COLS + BINARY_COLS]


def _nominal(X):
    return [c for c in X.select_dtypes(exclude="number").columns if c not in ORDINAL_COLS]


def low_card_cols(X):
    return [c for c in _nominal(X) if X[c].nunique() <= 10]


def high_card_cols(X):
    return [c for c in _nominal(X) if X[c].nunique() > 10]


def make_preprocessor():
    """Cleaning + feature engineering followed by the ColumnTransformer."""
    columns = ColumnTransformer([
        ("num", Pipeline([("log", SkewLog()), ("scale", StandardScaler())]), numeric_cols),
        ("ord", OrdinalEncoder(categories=[QUALITY_ORDER] * len(ORDINAL_COLS),
                               handle_unknown="use_encoded_value", unknown_value=-1), ORDINAL_COLS),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_card_cols),
        ("target", Pipeline([("encode", TargetEncoder(target_type="continuous", random_state=42)),
                             ("scale", StandardScaler())]), high_card_cols),
        ("flag", "passthrough", BINARY_COLS),
    ], verbose_feature_names_out=False)
    return Pipeline([("clean", HouseCleaner()), ("columns", columns)])
