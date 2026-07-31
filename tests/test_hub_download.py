"""Tests for the packaged Hugging Face downloader."""

import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vyvotts.checkpoint import MAIN_MODEL_HF_ID, MAIN_MODEL_REVISION
from vyvotts.cli.download import build_parser, run
from vyvotts.hub import (
    DEFAULT_IGNORE_PATTERNS,
    MAIN_MODEL_INFERENCE_FILES,
    download_snapshot,
    resolve_revision,
)


class HubDownloadTest(unittest.TestCase):
    def test_main_model_revision_is_pinned(self):
        self.assertEqual(resolve_revision(MAIN_MODEL_HF_ID, None), MAIN_MODEL_REVISION)
        self.assertIsNone(resolve_revision("owner/another-model", None))
        self.assertEqual(resolve_revision(MAIN_MODEL_HF_ID, "custom"), "custom")

    @patch("vyvotts.hub.get_token")
    @patch("vyvotts.hub.snapshot_download")
    def test_download_uses_environment_token_and_defaults(self, snapshot_download, get_token):
        snapshot_download.return_value = "/tmp/downloaded"

        with patch.dict(os.environ, {"HF_TOKEN": "environment-token"}):
            result = download_snapshot(
                repo_id=MAIN_MODEL_HF_ID,
                repo_type="model",
                local_dir=Path("target"),
            )

        self.assertEqual(result, Path("/tmp/downloaded"))
        get_token.assert_not_called()
        snapshot_download.assert_called_once_with(
            repo_id=MAIN_MODEL_HF_ID,
            repo_type="model",
            revision=MAIN_MODEL_REVISION,
            local_dir="target",
            ignore_patterns=list(DEFAULT_IGNORE_PATTERNS),
            allow_patterns=None,
            max_workers=8,
            token="environment-token",
        )

    @patch("vyvotts.hub.get_token", return_value="cached-token")
    @patch("vyvotts.hub.snapshot_download")
    def test_explicit_patterns_and_cached_token(self, snapshot_download, get_token):
        snapshot_download.return_value = "/tmp/downloaded"

        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            download_snapshot(
                repo_id="owner/dataset",
                repo_type="dataset",
                revision="revision",
                local_dir="target",
                ignore_patterns=[],
                allow_patterns=["data/*.parquet"],
                max_workers=2,
            )

        get_token.assert_called_once_with()
        snapshot_download.assert_called_once_with(
            repo_id="owner/dataset",
            repo_type="dataset",
            revision="revision",
            local_dir="target",
            ignore_patterns=[],
            allow_patterns=["data/*.parquet"],
            max_workers=2,
            token="cached-token",
        )

    def test_rejects_non_positive_worker_count(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            download_snapshot(
                repo_id=MAIN_MODEL_HF_ID,
                repo_type="model",
                local_dir="target",
                max_workers=0,
            )


class DownloadParserTest(unittest.TestCase):
    def test_parser_defaults_to_main_model(self):
        args = build_parser().parse_args([])

        self.assertEqual(args.repo_id, MAIN_MODEL_HF_ID)
        self.assertEqual(args.repo_type, "model")
        self.assertIsNone(args.revision)
        self.assertEqual(args.local_dir, Path("checkpoints"))
        self.assertEqual(args.max_workers, 8)
        self.assertFalse(args.full_snapshot)

    @patch("vyvotts.cli.download.download_snapshot")
    def test_run_forwards_repeated_patterns(self, download_snapshot):
        with tempfile.TemporaryDirectory() as directory:
            args = build_parser().parse_args(
                [
                    "--repo-id",
                    "owner/model",
                    "--revision",
                    "abc123",
                    "--local-dir",
                    directory,
                    "--ignore-pattern",
                    "*.md",
                    "--ignore-pattern",
                    "*.txt",
                    "--include-pattern",
                    "weights/*",
                    "--max-workers",
                    "3",
                ]
            )
            download_snapshot.return_value = Path(directory)

            result = run(args)

        self.assertEqual(result, Path(directory))
        download_snapshot.assert_called_once_with(
            repo_id="owner/model",
            repo_type="model",
            revision="abc123",
            local_dir=Path(directory),
            ignore_patterns=["*.md", "*.txt"],
            allow_patterns=["weights/*"],
            max_workers=3,
        )

    def test_run_accepts_a_preparsed_namespace(self):
        args = argparse.Namespace(
            repo_id=MAIN_MODEL_HF_ID,
            repo_type="model",
            revision=MAIN_MODEL_REVISION,
            local_dir=Path("target"),
            ignore_patterns=None,
            allow_patterns=None,
            max_workers=8,
        )
        with patch(
            "vyvotts.cli.download.download_snapshot",
            return_value=Path("target"),
        ) as download_snapshot:
            self.assertEqual(run(args), Path("target"))
        self.assertEqual(
            download_snapshot.call_args.kwargs["allow_patterns"],
            MAIN_MODEL_INFERENCE_FILES,
        )

    @patch("vyvotts.cli.download.download_snapshot")
    def test_full_snapshot_does_not_apply_inference_file_filter(self, download_snapshot):
        args = build_parser().parse_args(["--full-snapshot"])
        download_snapshot.return_value = Path("target")

        run(args)

        self.assertIsNone(download_snapshot.call_args.kwargs["allow_patterns"])


if __name__ == "__main__":
    unittest.main()
