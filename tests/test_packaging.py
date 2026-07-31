"""Tests for declarative project packaging metadata."""

import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).parents[1]


class PackagingMetadataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_project_metadata_is_declarative(self):
        project = self.metadata["project"]

        self.assertEqual(project["name"], "vyvotts")
        self.assertEqual(project["requires-python"], ">=3.10")
        self.assertEqual(project["dynamic"], ["version"])
        self.assertFalse((ROOT / "setup.py").exists())

    def test_requirements_remain_compatible_with_project_dependencies(self):
        requirements = {
            line.strip()
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        dependencies = set(self.metadata["project"]["dependencies"])
        optional_dependencies = {
            dependency
            for group in self.metadata["project"]["optional-dependencies"].values()
            for dependency in group
        }

        self.assertTrue(requirements.issubset(dependencies | optional_dependencies))
        self.assertIn("tomli>=2.0; python_version < '3.11'", dependencies)

    def test_installed_commands_target_packaged_modules(self):
        scripts = self.metadata["project"]["scripts"]

        self.assertEqual(scripts["vyvo-download"], "vyvotts.cli.download:main")
        for target in scripts.values():
            module_name, separator, function_name = target.partition(":")
            self.assertEqual(separator, ":")
            self.assertTrue(function_name)
            module_path = ROOT.joinpath(*module_name.split("."))
            self.assertTrue(
                module_path.with_suffix(".py").is_file() or (module_path / "__init__.py").is_file(),
                target,
            )

    def test_yaml_and_toml_configs_are_package_data(self):
        package_data = self.metadata["tool"]["setuptools"]["package-data"]["vyvotts"]

        self.assertIn("configs/*.yaml", package_data)
        self.assertIn("configs/*.toml", package_data)

    def test_downloader_is_not_a_root_script(self):
        self.assertFalse((ROOT / "hf_down.py").exists())
        self.assertTrue((ROOT / "vyvotts" / "hub.py").is_file())
        self.assertTrue((ROOT / "vyvotts" / "cli" / "download.py").is_file())


if __name__ == "__main__":
    unittest.main()
