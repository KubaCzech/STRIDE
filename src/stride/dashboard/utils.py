"""Helpers that translate between the settings of the dashboard and the datasets of STRIDE."""

from typing import Any

from stride.dashboard.config.dataset_schemas import DATASET_DEFAULT_PARAMS, get_dataset_schema
from stride.datasets import BaseDataset


def get_dataset_settings_schema(dataset: BaseDataset, window_len: int) -> list[dict]:
    """Get the settings schema for a dataset, adapting it for the dashboard if necessary."""
    name = dataset.name if hasattr(dataset, "name") else str(dataset)
    return get_dataset_schema(name, window_len=window_len)


def default_dataset_params(dataset: BaseDataset) -> dict[str, Any]:
    """Return the settings the dashboard starts a dataset with.

    Args:
        dataset: A registered dataset.

    Returns:
        The parameters of the dataset, with the defaults of the dashboard on top.
    """
    params = dataset.get_params()
    params.update(DATASET_DEFAULT_PARAMS.get(dataset.name, {}))
    return params


def accepted_params(dataset: BaseDataset, settings: dict[str, Any]) -> dict[str, Any]:
    """Keep the settings that are parameters of the dataset.

    The forms of the dashboard hold fields that a dataset does not have (the name of a preset, for
    one); `generate` rejects those.

    Args:
        dataset: Dataset that is about to be generated.
        settings: Settings by name.

    Returns:
        The settings whose name is a parameter of the dataset.
    """
    known = dataset.get_params()
    return {name: value for name, value in settings.items() if name in known}


def parse_drift_positions(value: Any) -> Any:
    """Turn the text of the drift-positions field into a list of sample positions.

    Args:
        value: Comma-separated positions such as `"28000, 52000"`, or a value that is not text.

    Returns:
        List of positions for text (empty for blank text); any other value unchanged.
    """
    if not isinstance(value, str):
        return value
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def generation_params(dataset: BaseDataset, settings: dict[str, Any], window_length: int) -> dict[str, Any]:
    """Translate the settings of the dashboard into the parameters of `dataset.generate`.

    Args:
        dataset: Dataset that is about to be generated.
        settings: Settings chosen in the dashboard; missing ones take their defaults.
        window_length: Window length chosen in the dashboard, in samples.

    Returns:
        Keyword arguments for `dataset.generate`: lengths given in windows are converted to
        samples, the text of the drift positions is parsed, and settings that the dataset does not
        have are left out.
    """
    params = default_dataset_params(dataset)
    params.update(settings)
    params["window_length"] = window_length
    for side in ("before", "after"):
        if f"n_windows_{side}" in params:
            params[f"n_samples_{side}"] = params.pop(f"n_windows_{side}") * window_length
    if "drift_positions" in params:
        params["drift_positions"] = parse_drift_positions(params["drift_positions"])
    return accepted_params(dataset, params)
