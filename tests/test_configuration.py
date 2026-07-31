"""Tests for packaged TOML inference profiles."""

import unittest

from vyvotts.configuration import load_inference_settings


class InferenceConfigurationTest(unittest.TestCase):
    def test_profiles_are_quality_ordered(self):
        settings = load_inference_settings()

        self.assertEqual(settings.profile("quality").solver, "heun")
        self.assertEqual(settings.profile("fast").solver, "euler")
        self.assertGreater(
            settings.profile("quality").num_steps,
            settings.profile("balanced").num_steps,
        )
        self.assertGreater(
            settings.profile("balanced").num_steps,
            settings.profile("fast").num_steps,
        )

    def test_duration_is_automatic_and_bounded(self):
        duration = load_inference_settings().duration

        self.assertEqual(duration.estimate("Hi"), 1.5)
        self.assertGreater(duration.estimate("A complete sentence for speech."), 1.5)
        self.assertEqual(duration.estimate("x" * 1000), 30.0)
        with self.assertRaisesRegex(ValueError, "at least"):
            duration.estimate("Hi", 1.0)

    def test_unknown_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown inference profile"):
            load_inference_settings().profile("one-step-noise")


if __name__ == "__main__":
    unittest.main()
