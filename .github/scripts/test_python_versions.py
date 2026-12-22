"""Keep Python CI and release builds aligned with the supported versions."""

import configparser
import re
import tomllib
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def matrix(workflow, job):
    path = ROOT / ".github" / "workflows" / workflow
    return yaml.safe_load(path.read_text())["jobs"][job]["strategy"]["matrix"]


class PythonVersionTests(unittest.TestCase):
    def setUp(self):
        package = configparser.ConfigParser()
        package.read(ROOT / "python" / "setup.cfg")
        self.versions = re.findall(
            r"Programming Language :: Python :: (3\.\d+)$",
            package["metadata"]["classifiers"],
            re.MULTILINE,
        )
        self.versions.sort(key=lambda v: int(v.split(".")[1]))
        self.assertEqual(package["options"]["python_requires"], f">={self.versions[0]}")

    def test_platform_coverage(self):
        jobs = matrix("python.yaml", "build_test_job")
        endpoints = [self.versions[0], self.versions[-1]]
        for os in ("ubuntu-latest", "macos-latest", "windows-latest"):
            with self.subTest(os=os):
                self.assertIn(os, jobs["os"])
                versions = [
                    v
                    for v in jobs["python-version"]
                    if {"os": os, "python-version": v} not in jobs["exclude"]
                ]
                self.assertCountEqual(
                    versions, self.versions if os == "ubuntu-latest" else endpoints
                )
        self.assertEqual(
            matrix("python.yaml", "lint")["python-version"], [self.versions[0]]
        )

    def test_wheel_coverage(self):
        releases = matrix("build-wheel.yaml", "build_wheels")["python"]
        self.assertCountEqual([row["version"] for row in releases], self.versions)
        threaded = matrix("python.yaml", "free_threaded")["python-version"]
        self.assertIn(self.versions[-1], threaded)
        selectors = []
        for row in releases:
            tag = row["version"].replace(".", "")
            self.assertEqual(str(row["tag"]), tag)
            selectors.append(f"cp{tag}-*")
            if row["version"] in threaded:
                selectors.append(f"cp{tag}t-*")
        config = tomllib.loads((ROOT / "python" / "pyproject.toml").read_text())
        self.assertCountEqual(config["tool"]["cibuildwheel"]["build"], selectors)
