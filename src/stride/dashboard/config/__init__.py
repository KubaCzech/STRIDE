"""Dashboard configuration and UI schema adapters."""

from .dataset_schemas import (
    DATASET_PRESETS,
    get_dataset_available_settings,
    get_dataset_schema,
)
from .model_schemas import (
    MODEL_PRESETS,
    MODEL_SETTINGS_SCHEMAS,
    get_model_available_settings,
    get_model_schema,
    get_model_settings_schema,
)

__all__ = [
    "MODEL_SETTINGS_SCHEMAS",
    "MODEL_PRESETS",
    "get_model_settings_schema",
    "get_model_schema",
    "get_model_available_settings",
    "DATASET_PRESETS",
    "get_dataset_schema",
    "get_dataset_available_settings",
]
