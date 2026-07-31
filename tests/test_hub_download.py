"""Tests for the packaged Hugging Face downloader."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from vyvotts.checkpoint import MAIN_MODEL_HF_ID, MAIN_MODEL_REVISION
from vyvotts.hub import (
    DEFAULT_IGNORE_PATTERNS,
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


if __name__ == "__main__":
    unittest.main()
