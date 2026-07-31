"""Tests for dependency-light audio quality calculations."""

import unittest

import torch

from vyvotts.quality import audio_metrics, normalize_transcript, word_error_rate


class QualityTest(unittest.TestCase):
    def test_normalization_ignores_case_and_punctuation(self):
        self.assertEqual(normalize_transcript("Hello, WORLD!"), ["HELLO", "WORLD"])

    def test_word_error_rate_counts_substitution_insertion_and_deletion(self):
        errors, rate = word_error_rate(
            "the quick brown fox",
            "the slow brown fox again",
        )

        self.assertEqual(errors, 2)
        self.assertEqual(rate, 0.5)

    def test_audio_metrics_report_duration_and_silence(self):
        waveform = torch.zeros(1, 48000)
        metrics = audio_metrics(waveform, 48000)

        self.assertEqual(metrics["duration_s"], 1.0)
        self.assertEqual(metrics["near_silence_ratio"], 1.0)
        self.assertEqual(metrics["clipping_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
