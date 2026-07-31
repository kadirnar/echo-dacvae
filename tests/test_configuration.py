"""Tests for packaged TOML inference profiles."""

import unittest

from vyvotts.configuration import load_inference_settings


class InferenceConfigurationTest(unittest.TestCase):
    def test_profiles_are_quality_ordered(self):
        settings = load_inference_settings()

        self.assertEqual(settings.profile("quality").solver, "heun")
        self.assertEqual(settings.profile("fast").solver, "euler")
        self.assertEqual(settings.profile("fast").cache_mode, "none")
        self.assertGreater(
            settings.profile("quality").num_steps,
            settings.profile("balanced").num_steps,
        )
        self.assertGreater(
            settings.profile("balanced").num_steps,
            settings.profile("fast").num_steps,
        )

    def test_turbo_uses_cache_without_reducing_solver_steps(self):
        settings = load_inference_settings()
        fast = settings.profile("fast")
        turbo = settings.profile("turbo")

        self.assertEqual(turbo.num_steps, fast.num_steps)
        self.assertEqual(turbo.solver, fast.solver)
        self.assertEqual(turbo.cache_mode, "cache_dit")
        self.assertEqual((turbo.cfg_min_t, turbo.cfg_max_t), (0.0, 1.0))

        with self.assertRaisesRegex(ValueError, "Euler"):
            turbo.with_overrides(solver="heun")
        with self.assertRaisesRegex(ValueError, "fixed CFG batch"):
            turbo.with_overrides(cfg_min_t=0.1)
        with self.assertRaisesRegex(ValueError, "alternating CFG"):
            turbo.with_overrides(cfg_mode="alternating")
        with self.assertRaisesRegex(ValueError, "at least 8 steps"):
            turbo.with_overrides(num_steps=7)

        uncached = turbo.with_overrides(cache_mode="none", solver="heun")
        self.assertEqual(uncached.cache_mode, "none")
        self.assertEqual(uncached.solver, "heun")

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

    def test_unknown_cache_mode_is_rejected(self):
        fast = load_inference_settings().profile("fast")

        with self.assertRaisesRegex(ValueError, "Unknown cache mode"):
            fast.with_overrides(cache_mode="mystery")


if __name__ == "__main__":
    unittest.main()
