"""Storage of the datasets a user saved: uploaded CSV files and semi-synthetic streams."""

import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "DATA_DIR_VARIABLE",
    "DatasetRegistry",
    "default_data_dir",
]

DATA_DIR_VARIABLE = "STRIDE_DATA_DIR"
"""Environment variable that names the directory of the saved datasets."""


def default_data_dir() -> Path:
    r"""Return the directory in which saved datasets are kept by default.

    The environment variable `STRIDE_DATA_DIR` names it. Without the variable it is the data
    directory of the user: `~/Library/Application Support/stride/datasets` on macOS,
    `%LOCALAPPDATA%\stride\datasets` on Windows, and `$XDG_DATA_HOME/stride/datasets`
    (`~/.local/share/stride/datasets`) elsewhere.

    Returns:
        Path of the directory. It is not created by this function.
    """
    configured = os.environ.get(DATA_DIR_VARIABLE)
    if configured:
        return Path(configured).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "stride" / "datasets"


class DatasetRegistry:
    """Saved datasets: the files in one directory and a JSON file that describes them.

    Reading a registry changes nothing on disk; the directory is created when the first dataset is
    saved.

    Args:
        data_dir: Directory of the files; by default `default_data_dir()`.
        registry_file: Name of the JSON file inside the directory.
    """

    def __init__(self, data_dir: str | os.PathLike | None = None, registry_file: str = "registry.json") -> None:
        self.data_dir = str(default_data_dir() if data_dir is None else data_dir)
        self.registry_path = os.path.join(self.data_dir, registry_file)
        self._load_registry()

    def _ensure_data_dir(self) -> None:
        os.makedirs(self.data_dir, exist_ok=True)

    def _load_registry(self) -> None:
        if os.path.exists(self.registry_path):
            with open(self.registry_path) as f:
                self.registry = json.load(f)
        else:
            self.registry = {}

    def _save_registry(self) -> None:
        self._ensure_data_dir()
        with open(self.registry_path, "w") as f:
            json.dump(self.registry, f, indent=4)

    def save_dataset(
        self,
        name: str,
        file_obj: Any,
        target_column: str,
        selected_features: list[str] | None = None,
    ) -> None:
        """Save an uploaded CSV file as a dataset.

        Args:
            name: Name under which the dataset is registered.
            file_obj: Content of the file: a file-like object or bytes.
            target_column: Name of the column that holds the labels.
            selected_features: Names of the feature columns to use; by default all but the target.
        """
        safe_filename = f"{name.replace(' ', '_')}.csv"
        file_path = os.path.join(self.data_dir, safe_filename)
        self._ensure_data_dir()

        # Save the file
        with open(file_path, "wb") as f:
            if hasattr(file_obj, "read"):
                # Reset pointer just in case
                file_obj.seek(0)
                f.write(file_obj.read())
            else:
                f.write(file_obj)

        # Update registry
        self.registry[name] = {
            "name": name,
            "filename": safe_filename,
            "type": "imported_csv",
            "target_column": target_column,
            "selected_features": selected_features,
        }
        self._save_registry()

    def save_semi_synthetic_dataset(
        self,
        name: str,
        df: Any,
        target_column: str,
        recipe: dict,
        selected_features: list[str] | None = None,
    ) -> None:
        """Save a semi-synthetic dataset synthesized from two empirical concepts."""
        safe_filename = f"{name.replace(' ', '_')}.csv"
        file_path = os.path.join(self.data_dir, safe_filename)
        self._ensure_data_dir()

        # Save DataFrame to CSV
        if hasattr(df, "to_csv"):
            df.to_csv(file_path, index=False)

        # Update registry
        feature_cols = (
            selected_features
            if selected_features is not None
            else [c for c in df.columns if c not in (target_column, "_concept")]
        )

        self.registry[name] = {
            "name": name,
            "filename": safe_filename,
            "type": "semi_synthetic",
            "display_name": f"{name} (Semi-Synthetic)",
            "target_column": target_column,
            "selected_features": feature_cols,
            "recipe": recipe,
        }
        self._save_registry()

    def list_datasets(self) -> dict[str, dict]:
        """Return the description of every saved dataset, by its name."""
        return self.registry

    def delete_dataset(self, name: str) -> None:
        """Remove a saved dataset and its file; an unknown name is ignored.

        Args:
            name: Name of the dataset.
        """
        if name in self.registry:
            dataset_info = self.registry[name]
            file_path = os.path.join(self.data_dir, dataset_info["filename"])

            if os.path.exists(file_path):
                os.remove(file_path)

            del self.registry[name]
            self._save_registry()

    def get_dataset_info(self, name: str) -> dict | None:
        """Return the description of a saved dataset, or None for an unknown name.

        Args:
            name: Name of the dataset.
        """
        return self.registry.get(name)

    def get_dataset_path(self, name: str) -> str | None:
        """Return the path of the file of a saved dataset, or None for an unknown name.

        Args:
            name: Name of the dataset.
        """
        info = self.get_dataset_info(name)
        if info:
            return os.path.join(self.data_dir, info["filename"])
        return None
