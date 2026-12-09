"""The public API is what `stride` and its subpackages list in `__all__`."""

import importlib
import inspect
import pkgutil
import unittest

import stride

# Copies of third-party code (see THIRD_PARTY_NOTICES.md); they are kept as they are and are not public API.
VENDORED = ("stride.recurrence.protree", "stride.datasets.protree_data")
# The dashboard is an application, not a library: importing its script would run it.
APPLICATION = ("stride.dashboard",)
METHOD_PACKAGES = {
    "stride.stats": ["DescriptiveStatisticsDetector", "StatisticalTestsDetector"],
    "stride.clustering": ["ClusterDriftDetector"],
    "stride.drift": ["ErrorRateDriftDescriptor"],
    "stride.boundary": ["DecisionBoundaryExplainer"],
    "stride.importance": ["FeatureImportanceExplainer"],
    "stride.recurrence": ["RecurringConceptAnalyzer"],
}


def _modules():
    """Yield `(name, module, is_package)` for `stride` and everything in it that can be imported."""
    yield "stride", stride, True
    for info in pkgutil.walk_packages(stride.__path__, "stride."):
        if info.name.startswith(VENDORED + APPLICATION):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:  # a module that needs an optional dependency
            continue
        yield info.name, module, info.ispkg


def _own_public_names(name: str, module) -> list[str]:
    """Names of the functions and classes that the module itself defines and does not mark private."""
    return [
        attribute
        for attribute, value in vars(module).items()
        if not attribute.startswith("_")
        and (inspect.isfunction(value) or inspect.isclass(value))
        and getattr(value, "__module__", None) == name
    ]


class TestPublicApi(unittest.TestCase):
    def test_every_package_defines_its_public_names(self):
        packages = [(name, module) for name, module, is_package in _modules() if is_package]
        self.assertGreaterEqual(len(packages), 11)
        for name, module in packages:
            with self.subTest(package=name):
                self.assertTrue(hasattr(module, "__all__"), "a package lists its public names in __all__")
                listed = list(module.__all__)
                self.assertEqual(len(listed), len(set(listed)), "no name is listed twice")
                self.assertEqual([n for n in listed if not hasattr(module, n)], [], "every listed name exists")

    def test_a_package_lists_everything_it_imports_from_its_own_modules(self):
        for name, module, is_package in _modules():
            if not is_package:
                continue
            imported = [
                attribute
                for attribute, value in vars(module).items()
                if not attribute.startswith("_")
                and (inspect.isfunction(value) or inspect.isclass(value))
                and (getattr(value, "__module__", "") or "").startswith(name + ".")
            ]
            with self.subTest(package=name):
                self.assertEqual(sorted(set(imported) - set(module.__all__)), [])

    def test_every_module_with_public_names_lists_them(self):
        for name, module, is_package in _modules():
            if is_package or name.rsplit(".", 1)[-1].startswith("_"):
                continue
            own = _own_public_names(name, module)
            if not own:
                continue
            with self.subTest(module=name):
                self.assertTrue(hasattr(module, "__all__"), "a module lists its public names in __all__")
                self.assertEqual(sorted(set(own) - set(module.__all__)), [], "a helper is private or listed")
                self.assertEqual([n for n in module.__all__ if not hasattr(module, n)], [])

    def test_every_method_has_its_own_package_next_to_the_others(self):
        for package, analyzers in METHOD_PACKAGES.items():
            module = importlib.import_module(package)
            for analyzer in analyzers:
                with self.subTest(analyzer=f"{package}.{analyzer}"):
                    self.assertIn(analyzer, module.__all__)
                    self.assertIs(getattr(stride, analyzer), getattr(module, analyzer))
                    self.assertIn(analyzer, stride.__all__)
            self.assertIn(package.split(".")[1], stride.__all__)

    def test_the_package_xai_is_gone(self):
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("stride.xai")
        self.assertFalse(hasattr(stride, "xai"))


if __name__ == "__main__":
    unittest.main()
