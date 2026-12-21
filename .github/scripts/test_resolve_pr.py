"""Regression tests for the read-only workflow_run resolver."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from resolve_pr import resolve, resolve_manual


class ResolveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.run_data: dict = {
            "repository": {"id": 1},
            "head_repository": {"id": 2, "full_name": "fork/repo"},
            "head_branch": "feature/a&b",
            "head_sha": "a" * 40,
            "pull_requests": [],
            "display_title": "Label PR 42",
        }
        self.pr: dict = {
            "number": 42,
            "state": "closed",
            "base": {"repo": {"id": 1}},
            "head": {"repo": {"id": 2}, "ref": "feature/a&b", "sha": "a" * 40},
        }
        api = patch("resolve_pr.subprocess.check_output")
        self.api = api.start()
        self.addCleanup(api.stop)

    def lookup(self, *pages: list) -> int | None:
        self.api.return_value = json.dumps(pages)
        return resolve(self.run_data, "org/repo", 1)

    def test_fork_without_links(self) -> None:
        self.assertEqual(self.lookup([], [self.pr]), 42)
        self.api.assert_called_once_with(
            [
                "gh",
                "api",
                "--paginate",
                "--slurp",
                "repos/org/repo/pulls?state=all&head=fork%3Afeature%2Fa%26b&per_page=100",
            ]
        )
        self.run_data["display_title"] = "Label PR unknown"
        self.assertEqual(self.lookup([self.pr]), 42)
        del self.run_data["display_title"]
        self.assertEqual(self.lookup([self.pr]), 42)

    def test_nullable_owner(self) -> None:
        self.run_data["head_repository"]["owner"] = None
        self.assertEqual(self.lookup([self.pr]), 42)
        self.assertIn("head=fork%3A", self.api.call_args.args[0][-1])

    def test_invalid_full_name_skipped(self) -> None:
        self.run_data["head_repository"]["full_name"] = "fork"
        self.assertIsNone(self.lookup([self.pr]))
        self.api.assert_not_called()

    def test_same_repository(self) -> None:
        self.pr["state"] = "open"
        self.run_data["head_repository"] = {"id": 1, "full_name": "org/repo"}
        self.run_data["pull_requests"] = [{"number": 42}]
        self.pr["head"]["repo"] = {"id": 1}
        self.assertEqual(self.lookup([self.pr]), 42)
        self.run_data["pull_requests"] = [{"number": 43}]
        self.assertIsNone(self.lookup([self.pr]))

    def test_pull_request_types(self) -> None:
        path = Path(__file__).resolve().parents[1] / "workflows/pr-label-request.yml"
        with path.open() as fh:
            data = yaml.load(fh, Loader=yaml.BaseLoader)
        self.assertCountEqual(
            data["on"]["pull_request"]["types"],
            ["opened", "edited", "reopened", "closed", "synchronize"],
        )

    def test_manual_valid(self) -> None:
        body = {
            "number": 123,
            "base": {"repo": {"id": 42, "full_name": "xorbitsai/xoscar"}},
        }
        self.api.return_value = json.dumps(body).encode()
        self.assertEqual(resolve_manual("123", "xorbitsai/xoscar", 42), 123)
        self.assertEqual(
            self.api.call_args.args[0],
            ["gh", "api", "repos/xorbitsai/xoscar/pulls/123"],
        )

    def test_manual_bad_input(self) -> None:
        for raw in (
            None,
            123,
            "",
            "0",
            "01",
            " 1",
            "1 2",
            "1-2",
            "1,2",
            "1\n",
            "1" * 11,
            "１２３",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                resolve_manual(raw, "xorbitsai/xoscar", 42)
        self.api.assert_not_called()

    def test_manual_rejects_bad_api(self) -> None:
        cases = [
            ("issue", {"number": 123}),
            (
                "cross",
                {
                    "number": 123,
                    "base": {"repo": {"id": 999, "full_name": "xorbitsai/xoscar"}},
                },
            ),
            (
                "wrong",
                {
                    "number": 124,
                    "base": {"repo": {"id": 42, "full_name": "xorbitsai/xoscar"}},
                },
            ),
            (
                "wrong full_name",
                {
                    "number": 123,
                    "base": {"repo": {"id": 42, "full_name": "other/repo"}},
                },
            ),
            (
                "string number",
                {
                    "number": "123",
                    "base": {"repo": {"id": 42, "full_name": "xorbitsai/xoscar"}},
                },
            ),
        ]
        for label, body in cases:
            with self.subTest(label=label), self.assertRaises(RuntimeError):
                self.api.return_value = json.dumps(body)
                resolve_manual("123", "xorbitsai/xoscar", 42)
        self.api.side_effect = subprocess.CalledProcessError(1, ["gh", "api"])
        with self.assertRaises(RuntimeError):
            resolve_manual("123", "xorbitsai/xoscar", 42)

    def test_lookup_requires_matching_head_sha(self) -> None:
        self.pr["head"]["sha"] = "b" * 40
        self.assertIsNone(self.lookup([self.pr]))
        self.run_data["head_sha"] = "b" * 40
        self.assertEqual(42, self.lookup([self.pr]))

    def test_lookup_null_associations_and_closed_mismatch_title(self) -> None:
        self.run_data["pull_requests"] = [None]
        self.assertEqual(42, self.lookup([self.pr]))
        self.run_data["pull_requests"] = [None, {"number": 43}]
        self.assertEqual(42, self.lookup([self.pr]))
        self.run_data.pop("display_title")
        self.assertIsNone(self.lookup([self.pr]))
        self.run_data["display_title"] = "Label PR unknown"
        self.assertIsNone(self.lookup([self.pr]))

    def test_same_sha_requires_unique_source(self) -> None:
        other = dict(self.pr, number=43)
        self.assertIsNone(self.lookup([self.pr], [other]))
        for change in ({"repo": {"id": 3}}, {"ref": "other"}, {"repo": None}):
            other["head"] = dict(self.pr["head"], **change)
            self.assertEqual(self.lookup([other, self.pr]), 42)
            self.assertIsNone(self.lookup([other]))

    def test_only_positive_api_numbers(self) -> None:
        self.run_data["display_title"] = "Label PR unknown"
        for number in ("42,43", True, 0, -1):
            with self.subTest(number=number):
                self.assertIsNone(self.lookup([dict(self.pr, number=number)]))

    def test_stale_or_unrelated(self) -> None:
        self.assertIsNone(self.lookup([]))
        self.assertIsNone(self.lookup([dict(self.pr, base={"repo": {"id": 3}})]))
        for field, value in (
            ("head_repository", None),
            ("repository", {"id": 3}),
            ("head_sha", "b" * 40),
            ("display_title", "Label PR 43"),
            ("display_title", "Label PR 42\nnumber=43"),
        ):
            with self.subTest(field=field), patch.dict(self.run_data, {field: value}):
                self.assertIsNone(self.lookup([self.pr]))

    def test_api_failure_propagates(self) -> None:
        self.api.side_effect = subprocess.CalledProcessError(1, "gh")
        with self.assertRaises(subprocess.CalledProcessError):
            self.lookup([self.pr])
