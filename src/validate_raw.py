import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, Check, DataFrameSchema

SALES_TRAIN_SCHEMA = DataFrameSchema(
    {
        "id": Column(int, checks=Check.ge(0), unique=True, nullable=False),
        "date": Column("datetime64[ns]", nullable=False),
        "store_nbr": Column(int, checks=Check.in_range(1, 54), nullable=False),
        "family": Column(str, checks=Check.str_length(min_value=1), nullable=False),
        "sales": Column(float, checks=Check.ge(0.0), nullable=False),
        "onpromotion": Column(int, checks=Check.ge(0), nullable=False),
    },
    strict=True,
)

STORES_SCHEMA = DataFrameSchema(
    {
        "store_nbr": Column(int, checks=Check.in_range(1, 54), unique=True, nullable=False),
        "city": Column(str, nullable=False),
        "state": Column(str, nullable=False),
        "type": Column(str, checks=Check.isin(["A", "B", "C", "D", "E"]), nullable=False),
        "cluster": Column(int, checks=Check.in_range(1, 17), nullable=False),
    },
    strict=True,
)

OIL_SCHEMA = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", unique=True, nullable=False),
        "dcoilwtico": Column(float, checks=Check.gt(0.0), nullable=True),
    },
    strict=True,
)

HOLIDAYS_SCHEMA = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", nullable=False),
        "type": Column(str, nullable=False),
        "locale": Column(str, nullable=False),
        "locale_name": Column(str, nullable=False),
        "description": Column(str, nullable=False),
        "transferred": Column(bool, nullable=False),
    },
    strict=True,
)

TRANSACTIONS_SCHEMA = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", nullable=False),
        "store_nbr": Column(int, checks=Check.in_range(1, 54), nullable=False),
        "transactions": Column(int, checks=Check.ge(0), nullable=False),
    },
    unique=["date", "store_nbr"],
    strict=True,
)


def validate_all(frames: dict[str, pd.DataFrame]) -> None:
    schemas = {
        "sales_train": SALES_TRAIN_SCHEMA,
        "stores": STORES_SCHEMA,
        "oil": OIL_SCHEMA,
        "holidays_events": HOLIDAYS_SCHEMA,
        "transactions": TRANSACTIONS_SCHEMA,
    }
    for name, schema in schemas.items():
        schema.validate(frames[name], lazy=True)
        print(f"[OK] Validated {name}: {len(frames[name]):,} rows")