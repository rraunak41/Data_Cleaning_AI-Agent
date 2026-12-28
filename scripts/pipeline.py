"""Shared boundary for dashboard and API."""
import pandas as pd

from scripts.data_cleaning import _is_surrogate_key
from scripts.preprocessing import encode_categoricals, handle_outliers_iqr, scale_features


def read_csv(source):
    headers = pd.read_csv(source, nrows=0).columns
    source.seek(0)
    df = pd.read_csv(source, dtype={c: "string" for c in headers if _is_surrogate_key(c)})
    if df.empty:
        raise ValueError("CSV needs a header and at least one data row.")
    return df


def records(df):
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


def preprocess_frame(df, exclude=None):
    protected = list(dict.fromkeys(exclude or []))
    if set(protected) - set(df.columns):
        raise ValueError("Choose exclusions from the current column names.")
    features = df.drop(columns=protected)
    features, counts = handle_outliers_iqr(features)
    features = scale_features(encode_categoricals(features))
    if set(protected) & set(features.columns):
        raise ValueError("An encoded feature would overwrite a protected column.")
    return pd.concat([features, df[protected]], axis=1), counts
