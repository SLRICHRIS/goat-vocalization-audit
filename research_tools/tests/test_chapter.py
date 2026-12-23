"""Offline runner tests. The only data inputs are files in the public checkout."""

import contextlib
import io
import os
import runpy
import subprocess
import sys
import unittest
from functools import partial
from unittest.mock import patch

from research_tools.chapter import ROOT, THREAD_LIMITS, Chapter, verify_manifest

CHAPTERS = ("advanced", "refits", "partitions", "generalization")


def record_steps(name, *options):
    """Capture actual CLI decisions without launching fits or changing output files."""
    directory = ROOT / name
    with (
        patch.object(sys, "argv", [str(directory / "run.py"), *options]),
        patch.object(sys, "path", sys.path.copy()),
        patch.object(Chapter, "run", autospec=True) as launch,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        runpy.run_path(str(directory / "run.py"), run_name="__main__")
    steps = [call.args[1:] for call in launch.call_args_list]
    for script, *_ in steps:
        if not (directory / (script + ".py")).is_file():
            raise FileNotFoundError(script)
    return steps


class ChapterTests(unittest.TestCase):
    def test_released_files_and_pinned_inputs(self):
        for name in CHAPTERS:
            with self.subTest(chapter=name):
                chapter = ROOT / name
                for manifest in ("INPUTS.sha256", "SHA256SUMS.txt"):
                    self.assertGreater(verify_manifest(chapter / manifest), 0)
                files = {
                    row.split("  ", 1)[1]
                    for row in (chapter / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
                }
                self.assertIn(name + "/run.py", files)
                self.assertIn("research_tools/chapter.py", files)
                self.assertIn("research_tools/__init__.py", files)

    def test_default_and_rebuilt_run_identical_numerical_checks(self):
        for name in CHAPTERS:
            with self.subTest(chapter=name):
                with patch(
                    "research_tools.chapter.verify_manifest", wraps=verify_manifest
                ) as verify:
                    steps = record_steps(name)
                    self.assertEqual(
                        [entry.args[0].name for entry in verify.call_args_list],
                        ["INPUTS.sha256", "SHA256SUMS.txt"],
                    )
                    verify.reset_mock()
                    self.assertEqual(steps, record_steps(name, "--rebuilt"))
                    verify.assert_called_once_with(ROOT / name / "INPUTS.sha256")
                self.assertTrue(steps[-1][0].startswith("tests/"))
                for step in steps:
                    if step[0].startswith("src/"):
                        self.assertEqual(step[1:], ("--check",))

    def test_refit_worker_and_reference_options(self):
        jobs = {
            "advanced": ("src/order",),
            "refits": ("src/train", "--workers", "4"),
            "partitions": ("src/phase35", "--jobs", "4"),
            "generalization": ("src/refit38", "--jobs", "6"),
        }
        for name, fit in jobs.items():
            with self.subTest(chapter=name):
                with patch(
                    "research_tools.chapter.verify_manifest", wraps=verify_manifest
                ) as verify:
                    steps = record_steps(name, "--refit")
                    verify.assert_called_once_with(ROOT / name / "INPUTS.sha256")
                self.assertIn(fit, steps)
                self.assertLess(steps.index(fit), steps.index(("src/report",)))
        p = record_steps("partitions", "--refit", "--reference", "--jobs", "3")
        self.assertIn(("src/phase34", "--jobs", "2"), p)
        self.assertIn(("src/phase35", "--jobs", "3", "--reference"), p)
        r = record_steps("refits", "--refit", "--reference", "--jobs", "3")
        self.assertIn(("src/train", "--workers", "3", "--reference"), r)
        self.assertIn(("src/phase32", "--jobs", "3", "--reference"), r)

    def test_reject_invalid_modes_before_work(self):
        for name in CHAPTERS:
            for flags in (("--refit", "--rebuilt"), ("--reference",), ("--jobs", "0")):
                with (
                    self.subTest(chapter=name, options=flags),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as error,
                ):
                    record_steps(name, *flags)
                self.assertEqual(error.exception.code, 2)

    def test_command_environment_and_failure_handling(self):
        chapter = Chapter(ROOT / "refits")
        before = dict(os.environ)
        capture = partial(subprocess.run, capture_output=True)
        with (
            patch("subprocess.run", wraps=capture) as execute,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                chapter.run("run", "--jobs", "0")
            options = execute.call_args.kwargs
            self.assertEqual(options["cwd"], ROOT)
            self.assertTrue(options["check"])
            self.assertEqual(options["env"]["MPLBACKEND"], "Agg")
            for name, value in THREAD_LIMITS.items():
                self.assertEqual(options["env"][name], value)
        self.assertEqual(before, os.environ)
        with self.assertRaises(ValueError):
            chapter.run("../tests/check_release")

    def test_direct_execution_from_another_folder_and_assertion_guard(self):
        for name in CHAPTERS:
            command = [sys.executable, str(ROOT / name / "run.py"), "--help"]
            with self.subTest(chapter=name):
                subprocess.run(command, cwd=ROOT / "docs", check=True, capture_output=True)
                blocked = subprocess.run(
                    [sys.executable, "-O", *command[1:]],
                    cwd=ROOT / "docs",
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(blocked.returncode, 0)
                self.assertIn("assertions must be enabled", blocked.stderr)


if __name__ == "__main__":
    unittest.main()
