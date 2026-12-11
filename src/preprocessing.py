"""Ön işleme hattı. Tüm istatistikler yalnızca fit edilen (eğitim) veriden öğrenilir."""
import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from . import config


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Aykırı değer baskılama: değerleri eğitim setinin %1 - %99 aralığına kırpar."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _target_encoder():
    # scikit-learn 1.9'da rastgelelik ayarı `cv` nesnesi üzerinden veriliyor.
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):
        return TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=config.SEED))
    return TargetEncoder(random_state=config.SEED)


def build_preprocessor(columns) -> ColumnTransformer:
    numeric = [c for c in config.NUMERIC_COLS if c in columns]
    target_enc = [c for c in config.TARGET_ENC_COLS if c in columns]
    onehot = [c for c in columns if c not in numeric + target_enc]

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper()),
        ("scale", StandardScaler()),
    ])
    onehot_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                                 drop="if_binary", sparse_output=False)),
    ])
    target_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", _target_encoder()),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [("num", numeric_pipe, numeric),
         ("te", target_pipe, target_enc),
         ("cat", onehot_pipe, onehot)],
        verbose_feature_names_out=False,
    )
