import polars as pl
from .features_types import SCHEMA


def clear_df(df: pl.DataFrame) -> pl.DataFrame:
    none_values = ["None", "nan"]
    df = (
        df.with_columns(pl.col("dp_address_unique_regions").str.split(","))
        .with_columns(pl.col(pl.String).replace(none_values, None))
        .with_columns(pl.col(pl.String).str.replace(",", "."))
        .cast(SCHEMA)
    )
    return df
