"""Tests for synchronized realtime timing fields."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vyvotts.configuration import load_inference_settings
from vyvotts.inference_realtime import RealtimeTTSInference


class FakeTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(character) for character in text]


class ConstantVelocityModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, latents, conditioning_ids, timesteps, attention_mask=None):
        del conditioning_ids, timesteps, attention_mask
        return torch.ones_like(latents)


class RealtimeTimingTest(unittest.TestCase):
    @staticmethod
    def create_runtime() -> RealtimeTTSInference:
        tts = RealtimeTTSInference.__new__(RealtimeTTSInference)
        tts.device = torch.device("cpu")
        tts.cache_mode = None
        tts.compile_model = False
        tts.compile_mode = "reduce-overhead"
        tts._compiled_cache_session = None
        tts._uncompiled_backbone = None
        tts._uncompiled_decode = None
        tts._cache_finalizer = None
        tts.latent_size = 2
        tts.frame_rate = 4
        tts.sample_rate = 16
        tts.tokenizer = FakeTokenizer()
        tts.settings = load_inference_settings()
        tts.supports_voice_cloning = False
        tts.flow_model = ConstantVelocityModel()
        tts._decode = lambda latents: torch.zeros(1, 1, latents.shape[-1] * 4)
        return tts

    def test_context_manager_returns_and_closes_runtime(self):
        tts = self.create_runtime()

        with patch.object(tts, "close") as close:
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                with tts as entered:
                    self.assertIs(entered, tts)
                    raise RuntimeError("generation failed")

        close.assert_called_once_with()

    def test_reports_first_step_and_first_audio(self):
        tts = self.create_runtime()
        tts.cache_mode = "none"

        audio, timings = tts.synthesize_fast(
            "test",
            num_steps=2,
            solver="euler",
            cfg_scale=1.0,
            cfg_mode="joint",
            duration=1.5,
            return_timing=True,
        )

        self.assertEqual(tuple(audio.shape), (24,))
        self.assertIn("ttft", timings)
        self.assertIn("ttfa", timings)
        self.assertLessEqual(timings["ttft"], timings["ttfa"])
        self.assertEqual(timings["total"], timings["ttfa"])

    def test_compilation_installs_cache_hooks_before_compiling_the_backbone(self):
        tts = self.create_runtime()
        original_backbone = object()
        hooked_backbone = object()
        compiled_backbone = object()
        original_decode = object()
        compiled_decode = object()
        tts.flow_model = SimpleNamespace(dit=original_backbone)
        tts._decode = original_decode
        tts.cache_mode = "cache_dit"
        events = []

        class FakeAPI:
            @staticmethod
            def set_compile_configs(**kwargs):
                events.append(("configure", kwargs))

        class FakeCacheDiTSession:
            api = FakeAPI()
            backbone = hooked_backbone

            def __init__(self, model, *, num_steps):
                self.model = model
                self.num_steps = num_steps
                self.closed = False

            def __enter__(self):
                events.append(("enable", self.model.dit))
                return self

            def close(self):
                self.closed = True

        class FakeFinalizer:
            alive = True

            def detach(self):
                self.alive = False

        def fake_compile(model, **kwargs):
            events.append(("compile", model, kwargs))
            return compiled_backbone if model is hooked_backbone else compiled_decode

        with (
            patch("vyvotts.inference_realtime.CacheDiTSession", FakeCacheDiTSession),
            patch("vyvotts.inference_realtime.torch.compile", side_effect=fake_compile),
            patch("vyvotts.inference_realtime.weakref.finalize", return_value=FakeFinalizer()),
        ):
            tts._enable_compilation("reduce-overhead")

        self.assertEqual(events[0], ("enable", original_backbone))
        self.assertEqual(
            events[1],
            ("configure", {"cuda_graphs": True, "use_fast_math": False}),
        )
        self.assertEqual(
            events[2],
            ("compile", hooked_backbone, {"mode": "reduce-overhead", "dynamic": False}),
        )
        self.assertEqual(
            events[3],
            (
                "compile",
                original_decode,
                {
                    "dynamic": False,
                    "options": {
                        "triton.cudagraphs": True,
                        "coordinate_descent_tuning": False,
                        "coordinate_descent_check_all_directions": False,
                    },
                },
            ),
        )
        self.assertIs(tts.flow_model.dit, compiled_backbone)
        self.assertIs(tts._decode, compiled_decode)
        self.assertIs(tts._uncompiled_backbone, original_backbone)
        self.assertTrue(tts.compile_model)

        session = tts._compiled_cache_session
        tts.close()
        self.assertTrue(session.closed)
        self.assertIs(tts.flow_model.dit, original_backbone)
        self.assertIs(tts._decode, original_decode)
        self.assertFalse(tts.compile_model)

    def test_turbo_profile_uses_block_cache_at_the_same_step_count(self):
        tts = self.create_runtime()
        captured = {}

        class FakeCacheDiTSession:
            def __init__(self, model, *, num_steps):
                captured["model"] = model
                captured["session_steps"] = num_steps
                self.stats = SimpleNamespace(
                    version="1.5.0",
                    cached_steps=5,
                    executed_steps=num_steps,
                    cache_ratio=5 / num_steps,
                    baseline_block_calls=num_steps * 24,
                    estimated_block_calls=num_steps * 24 - 5 * 16,
                    block_work_reduction=(5 * 16) / (num_steps * 24),
                )

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                del exc_type, exc, traceback

        def fake_sample(**kwargs):
            captured["solver_steps"] = kwargs["num_steps"]
            captured["solver"] = kwargs["solver"]
            captured["scm_ctx"] = kwargs["scm_ctx"]
            captured["fuse_cfg_branches"] = kwargs["fuse_cfg_branches"]
            return torch.zeros(kwargs["latent_shape"])

        with (
            patch("vyvotts.inference_realtime.CacheDiTSession", FakeCacheDiTSession),
            patch("vyvotts.inference_realtime.ODESolver.sample", side_effect=fake_sample),
            patch("vyvotts.inference_realtime.create_scm_context") as legacy_cache,
        ):
            _, timings = tts.synthesize_fast(
                "test",
                config=tts.generation_profile("turbo"),
                duration=1.5,
                return_timing=True,
            )

        self.assertEqual(captured["session_steps"], 16)
        self.assertEqual(captured["solver_steps"], 16)
        self.assertEqual(captured["solver"], "euler")
        self.assertIsNone(captured["scm_ctx"])
        self.assertTrue(captured["fuse_cfg_branches"])
        legacy_cache.assert_not_called()
        self.assertEqual(timings["cached_steps"], 5.0)
        self.assertEqual(timings["total_steps"], 16.0)
        self.assertLess(timings["estimated_block_calls"], timings["baseline_block_calls"])

    def test_cache_dit_override_rejects_the_fast_profiles_cfg_window(self):
        tts = self.create_runtime()

        with self.assertRaisesRegex(ValueError, "fixed CFG batch"):
            tts.synthesize_fast(
                "test",
                config=tts.generation_profile("fast"),
                cache_mode="cache_dit",
                duration=1.5,
            )

    def test_explicit_none_allows_overriding_the_turbo_solver(self):
        tts = self.create_runtime()
        captured = {}

        def fake_sample(**kwargs):
            captured["solver"] = kwargs["solver"]
            captured["fuse_cfg_branches"] = kwargs["fuse_cfg_branches"]
            return torch.zeros(kwargs["latent_shape"])

        class UnexpectedCacheSession:
            def __init__(self, *args, **kwargs):
                del args, kwargs
                raise AssertionError("Cache-DiT session should not be created")

        with (
            patch("vyvotts.inference_realtime.ODESolver.sample", side_effect=fake_sample),
            patch("vyvotts.inference_realtime.CacheDiTSession", UnexpectedCacheSession),
        ):
            tts.synthesize_fast(
                "test",
                config=tts.generation_profile("turbo"),
                cache_mode="none",
                solver="heun",
                duration=1.5,
            )

        self.assertEqual(captured["solver"], "heun")
        self.assertFalse(captured["fuse_cfg_branches"])

    def test_compiled_runtime_fuses_cfg_without_cache(self):
        tts = self.create_runtime()
        tts.compile_model = True
        captured = {}

        def fake_sample(**kwargs):
            captured["fuse_cfg_branches"] = kwargs["fuse_cfg_branches"]
            return torch.zeros(kwargs["latent_shape"])

        with patch("vyvotts.inference_realtime.ODESolver.sample", side_effect=fake_sample):
            tts.synthesize_fast(
                "test",
                config=tts.generation_profile("turbo").with_overrides(cache_mode="none"),
                duration=1.5,
            )

        self.assertTrue(captured["fuse_cfg_branches"])


if __name__ == "__main__":
    unittest.main()
