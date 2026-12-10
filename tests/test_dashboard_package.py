"""The dashboard is a subpackage of `stride` that uses only its public API, and the only one that knows Streamlit."""

import ast
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import stride
from stride.dashboard import cli
from stride.datasets import DATA_DIR_VARIABLE, DatasetRegistry, default_data_dir
from stride.exceptions import OptionalDependencyError

# The package is read where it is installed, which is `site-packages` after a regular `pip install .`;
# the files of the repository are found from this file.
PACKAGE = Path(stride.__file__).parent
ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = PACKAGE / "dashboard"


def _imports(path: Path):
    """Yield `(module, names)` for every import statement of a file; `names` is None for `import x`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module, [alias.name for alias in node.names]


class TestLayering(unittest.TestCase):
    def test_nothing_outside_the_dashboard_imports_streamlit_or_the_dashboard(self):
        offenders = []
        for path in PACKAGE.rglob("*.py"):
            if DASHBOARD in path.parents:
                continue
            for module, _ in _imports(path):
                if module.split(".")[0] in ("streamlit", "dashboard") or module.startswith("stride.dashboard"):
                    offenders.append(f"{path.relative_to(PACKAGE)}: {module}")
        self.assertEqual(offenders, [])

    def test_importing_stride_does_not_import_the_dashboard(self):
        code = "import sys, stride; print(any(m.startswith(('streamlit', 'stride.dashboard')) for m in sys.modules))"
        import subprocess

        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "False")

    def test_the_dashboard_imports_only_public_names_of_stride(self):
        offenders = []
        files = sorted(DASHBOARD.rglob("*.py"))
        self.assertGreater(len(files), 15)
        for path in files:
            for module, names in _imports(path):
                if not module.startswith("stride") or module.startswith("stride.dashboard"):
                    continue
                where = f"{path.relative_to(DASHBOARD)}: {module}"
                if module.count(".") > 1:
                    offenders.append(f"{where} lies below the level of a subpackage")
                    continue
                public = importlib.import_module(module).__all__
                offenders.extend(f"{where}.{name} is not public" for name in names or [] if name not in public)
        self.assertEqual(offenders, [])


class TestThinClient(unittest.TestCase):
    """The dashboard shows figures of the library; it draws none itself."""

    def test_the_dashboard_imports_no_plotting_library_but_pyplot(self):
        offenders = []
        for path in sorted(DASHBOARD.rglob("*.py")):
            for module, names in _imports(path):
                # `Figure` is the type of what the library returns; it is imported for annotations only.
                if module == "matplotlib.figure" and names == ["Figure"]:
                    continue
                # The application selects the backend of Matplotlib, see the test below.
                if module == "matplotlib" and path.name == "app.py":
                    continue
                if module.split(".")[0] in ("plotly", "seaborn") or (
                    module.split(".")[0] == "matplotlib" and module != "matplotlib.pyplot"
                ):
                    offenders.append(f"{path.relative_to(DASHBOARD)}: {module}")
        self.assertEqual(offenders, [])

    def test_the_application_selects_a_backend_without_windows(self):
        # Streamlit runs the script in a worker thread; a window backend fails there (macOS).
        tree = ast.parse((DASHBOARD / "app.py").read_text(encoding="utf-8"))
        uses = [
            (node.func.attr, [argument.value for argument in node.args if isinstance(argument, ast.Constant)])
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "matplotlib"
        ]
        self.assertEqual(uses, [("use", ["Agg"])])

    def test_pyplot_is_used_only_to_release_figures(self):
        offenders = []
        for path in sorted(DASHBOARD.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                is_pyplot = isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "plt"
                if is_pyplot and node.attr != "close":
                    offenders.append(f"{path.relative_to(DASHBOARD)}:{node.lineno}: plt.{node.attr}")
        self.assertEqual(offenders, [])

    def test_no_tab_calls_methods_that_draw_on_axes(self):
        drawing = {
            "plot",
            "scatter",
            "bar",
            "barh",
            "hist",
            "imshow",
            "axvline",
            "axhline",
            "add_trace",
            "add_vline",
            "add_vrect",
        }
        offenders = []
        for path in sorted(DASHBOARD.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in drawing:
                    owner = node.func.value
                    # `explanation.plot("name")` asks the library for a figure.
                    if node.func.attr == "plot" and node.args and isinstance(node.args[0], ast.Constant):
                        continue
                    offenders.append(f"{path.relative_to(DASHBOARD)}:{node.lineno}: {ast.unparse(owner)}.{node.func.attr}")
        self.assertEqual(offenders, [])


class TestCommand(unittest.TestCase):
    def test_the_app_is_shipped_with_its_style_sheet(self):
        self.assertTrue(cli.app_path().is_file())
        self.assertEqual(cli.app_path().parent, DASHBOARD)
        self.assertTrue((DASHBOARD / "assets" / "styles.css").is_file())

    def test_the_command_runs_the_app_with_streamlit_and_passes_options_on(self):
        try:
            from streamlit.web import cli as streamlit_cli
        except ImportError:
            self.skipTest("streamlit is not installed")
        with (
            mock.patch.object(streamlit_cli, "main", return_value=0) as run,
            mock.patch.object(sys, "argv", ["stride-dashboard"]),
        ):
            code = cli.main(["--server.port", "8502"])
            arguments = list(sys.argv)

        run.assert_called_once()
        self.assertEqual(code, 0)
        self.assertEqual(arguments, ["streamlit", "run", str(cli.app_path()), "--server.port", "8502"])

    def test_without_streamlit_the_command_names_the_extra(self):
        with (
            mock.patch.dict(sys.modules, {"streamlit": None, "streamlit.web": None}),
            self.assertRaises(OptionalDependencyError) as raised,
        ):
            cli.main([])

        self.assertEqual(raised.exception.extra_name, "dashboard")

    def test_the_entry_script_of_the_repository_runs_the_packaged_app(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit is not installed")
        script = ROOT / "dashboard" / "app.py"
        if not script.is_file():
            self.skipTest("not running from a clone of the repository")

        app = AppTest.from_file(str(script), default_timeout=300).run()

        self.assertEqual([str(error.value) for error in app.exception], [])
        self.assertEqual(len(app.radio(key="active_tab").options), 8)

    def test_the_command_is_registered(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('stride-dashboard = "stride.dashboard.cli:main"', text)


class TestDataDirectory(unittest.TestCase):
    def test_the_environment_variable_names_the_directory(self):
        with mock.patch.dict(os.environ, {DATA_DIR_VARIABLE: "~/my-streams"}):
            self.assertEqual(default_data_dir(), Path.home() / "my-streams")

    def test_without_the_variable_it_is_the_data_directory_of_the_user(self):
        cases = {
            "darwin": ({}, Path.home() / "Library" / "Application Support" / "stride" / "datasets"),
            "linux": ({"XDG_DATA_HOME": "/xdg"}, Path("/xdg") / "stride" / "datasets"),
            "linux2": ({}, Path.home() / ".local" / "share" / "stride" / "datasets"),
            "win32": ({"LOCALAPPDATA": "/local"}, Path("/local") / "stride" / "datasets"),
        }
        for platform, (environment, expected) in cases.items():
            with (
                self.subTest(platform=platform),
                mock.patch.dict(os.environ, environment, clear=True),
                mock.patch.object(sys, "platform", platform),
            ):
                self.assertEqual(default_data_dir(), expected)

    def test_the_default_registry_uses_that_directory(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {DATA_DIR_VARIABLE: folder}):
            self.assertEqual(DatasetRegistry().data_dir, folder)

    def test_reading_a_registry_creates_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "not" / "there"
            registry = DatasetRegistry(data_dir=target)

            self.assertEqual(registry.list_datasets(), {})
            self.assertIsNone(registry.get_dataset_path("anything"))
            self.assertFalse(target.exists())

    def test_saving_creates_the_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "new" / "place"
            registry = DatasetRegistry(data_dir=target)
            registry.save_dataset("stream", b"a,label\n1,0\n2,1\n", "label")

            self.assertTrue((target / "stream.csv").is_file())
            self.assertEqual(list(DatasetRegistry(data_dir=target).list_datasets()), ["stream"])


if __name__ == "__main__":
    unittest.main()
