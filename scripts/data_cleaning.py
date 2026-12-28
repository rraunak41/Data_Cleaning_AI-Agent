"""Normalize first, then deduplicate whole records and audit missing values."""
import re

import pandas as pd

NULL_LITERALS = {"", "nan", "none", "null", "na", "n/a"}


def _to_snake_case(name):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name).strip())
    return re.sub(r"[\W_]+", "_", name).strip("_").lower()


def _is_surrogate_key(name):
    name = _to_snake_case(name)
    return name == "id" or name.endswith("_id")


def clean_data(df):
    names = [_to_snake_case(c) for c in df.columns]
    if not all(names) or len(names) != len(set(names)):
        raise ValueError("Rename empty or overlapping column names before cleaning.")
    df = df.copy()
    df.columns = names
    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].map(
            lambda v: (None if v.strip().lower() in NULL_LITERALS else v.strip())
            if isinstance(v, str) else v
        )

    initial = len(df)
    before = df.isna().sum()
    df = df.drop_duplicates().copy()
    audit = []
    for col in names:
        values = df[col]
        missing = int(values.isna().sum())
        action = "No change"
        if missing:
            if _is_surrogate_key(col) or missing == len(df):
                action = "Review manually"
            elif pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                df[col] = values.fillna(values.median())
                action = "Median"
            else:
                df[col] = values.fillna(values.mode().iloc[0])
                action = "Mode"
        remaining = int(df[col].isna().sum())
        audit.append(dict(column=col, missing_before=int(before[col]), method=action,
                          filled=missing - remaining, remaining=remaining))

    return df, dict(initial_rows=initial, final_rows=len(df),
                    duplicates_dropped=initial - len(df), nulls_before=int(before.sum()),
                    nulls_after=int(df.isna().sum().sum()), columns=names, audit=audit)
