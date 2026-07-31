"""Tests for synchronized realtime timing fields."""

import unittest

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
    def test_reports_first_step_and_first_audio(self):
        tts = RealtimeTTSInference.__new__(RealtimeTTSInference)
        tts.device = torch.device("cpu")
        tts.cache_mode = "none"
        tts.latent_size = 2
        tts.frame_rate = 4
        tts.sample_rate = 16
        tts.tokenizer = FakeTokenizer()
        tts.settings = load_inference_settings()
        tts.supports_voice_cloning = False
        tts.flow_model = ConstantVelocityModel()
        tts._decode = lambda latents: torch.zeros(1, 1, latents.shape[-1] * 4)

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


if __name__ == "__main__":
    unittest.main()
