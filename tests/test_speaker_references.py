"""Tests for leak-free speaker reference selection."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np

from vyvotts.dataset.prepare_dataset import save_dataset
from vyvotts.dataset.speaker_references import (
    build_speaker_index,
    select_reference_indices,
)


class FakeDataset:
    column_names = ["speaker_id"]

    def __init__(self):
        self.rows = [{"speaker_id": "a"}, {"speaker_id": "a"}, {"speaker_id": "b"}]

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self.rows]
        return self.rows[key]


class SpeakerReferenceTest(unittest.TestCase):
    def test_target_utterance_is_never_selected(self):
        dataset = FakeDataset()
        index = build_speaker_index(dataset, "speaker_id")

        self.assertEqual(
            select_reference_indices(
                index,
                speaker_id="a",
                target_index=0,
                maximum_utterances=3,
                seed=1,
            ),
            [1],
        )
        self.assertEqual(
            select_reference_indices(
                index,
                speaker_id="b",
                target_index=2,
                maximum_utterances=3,
                seed=1,
            ),
            [],
        )

    def test_prepared_dataset_preserves_speaker_latents(self):
        sample = {
            "latents": np.zeros((2, 3), dtype=np.float32),
            "conditioning_ids": [1],
            "speaker_latents": np.zeros((2, 4), dtype=np.float32),
        }
        dataset = MagicMock()
        dataset.__len__.return_value = 1

        with TemporaryDirectory() as directory:
            with patch(
                "vyvotts.dataset.prepare_dataset.Dataset.from_dict",
                return_value=dataset,
            ) as from_dict:
                save_dataset([sample], directory)

        self.assertIn("speaker_latents", from_dict.call_args.args[0])
        dataset.save_to_disk.assert_called_once()


if __name__ == "__main__":
    unittest.main()
