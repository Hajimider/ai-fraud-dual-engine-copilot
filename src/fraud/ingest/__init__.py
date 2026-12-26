"""Data ingestion, validation, synthetic demo generation, and temporal splitting."""

from fraud.ingest.loader import (
    BLOCK_DAYS,
    FULL_EXPECTED_BLOCKS,
    FULL_EXPECTED_DAYS,
    FULL_EXPECTED_ROWS,
    MATURITY_DAYS,
    MATURITY_SECONDS,
    REQUIRED_COLUMNS,
    DataValidationError,
    IngestResult,
    build_temporal_splits,
    generate_demo_dataset,
    load_full_ieee,
    validate_transactions_df,
)

__all__ = [
    "BLOCK_DAYS",
    "FULL_EXPECTED_BLOCKS",
    "FULL_EXPECTED_DAYS",
    "FULL_EXPECTED_ROWS",
    "MATURITY_DAYS",
    "MATURITY_SECONDS",
    "REQUIRED_COLUMNS",
    "DataValidationError",
    "IngestResult",
    "build_temporal_splits",
    "generate_demo_dataset",
    "load_full_ieee",
    "validate_transactions_df",
]
