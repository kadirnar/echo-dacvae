"""Tests for dependency-light audio quality calculations."""

import unittest

import torch

from vyvotts.quality import (
    audio_metrics,
    cross_lingual_quality_report,
    normalize_transcript,
    speaker_similarity,
    transcript_error_rate,
    word_error_rate,
)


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

    def test_east_asian_scripts_use_character_error_rate(self):
        result = transcript_error_rate("こんにちは世界", "こんにちは世間", language="ja")

        self.assertEqual(result["metric"], "cer")
        self.assertEqual(result["errors"], 1)

    def test_multilingual_latin_text_uses_word_error_rate(self):
        result = transcript_error_rate(
            "Bonjour, le monde !",
            "bonjour le vaste monde",
            language="fr",
        )

        self.assertEqual(result["metric"], "wer")
        self.assertEqual(result["errors"], 1)

    def test_speaker_similarity_rejects_incomparable_embeddings(self):
        self.assertAlmostEqual(
            speaker_similarity(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0])),
            1.0,
        )
        with self.assertRaisesRegex(ValueError, "same flattened shape"):
            speaker_similarity(torch.ones(2), torch.ones(3))

    def test_cross_lingual_report_keeps_both_language_roles(self):
        report = cross_lingual_quality_report(
            "hola mundo",
            "hola mundo",
            torch.tensor([1.0, 1.0]),
            torch.tensor([1.0, 0.9]),
            target_language="es",
            reference_language="en",
            asr_model="fixed-asr-v1",
            speaker_verification_model="fixed-sv-v1",
        )

        self.assertEqual(
            report["language_pair"],
            {"target": "es", "reference": "en", "cross_lingual": True},
        )
        self.assertEqual(report["intelligibility"]["error_rate"], 0.0)
        self.assertGreater(report["speaker_similarity"], 0.99)
        self.assertEqual(
            report["models"],
            {"asr": "fixed-asr-v1", "speaker_verification": "fixed-sv-v1"},
        )
        self.assertIsNone(report["passed"])

    def test_cross_lingual_thresholds_are_explicit_and_optional(self):
        report = cross_lingual_quality_report(
            "hola mundo",
            "hola mundo",
            torch.tensor([1.0, 0.0]),
            torch.tensor([1.0, 0.0]),
            target_language="es",
            reference_language="en",
            maximum_error_rate=0.1,
            minimum_speaker_similarity=0.9,
        )

        self.assertEqual(
            report["checks"],
            {"intelligibility": True, "speaker_similarity": True},
        )
        self.assertTrue(report["passed"])

        with self.assertRaisesRegex(ValueError, "maximum_error_rate"):
            cross_lingual_quality_report(
                "hola",
                "hola",
                torch.ones(2),
                torch.ones(2),
                target_language="es",
                reference_language="en",
                maximum_error_rate=1.1,
            )


if __name__ == "__main__":
    unittest.main()
