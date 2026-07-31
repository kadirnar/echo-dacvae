"""Speaker-reference propagation tests for every ODE solver."""

import unittest
from unittest.mock import patch

import torch

from vyvotts.solvers.ode_solver import ODESolver


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.references = []
        self.masks = []
        self.cfg_calls = 0

    def forward(
        self,
        latents,
        conditioning_ids,
        timesteps,
        attention_mask=None,
        speaker_latent=None,
        use_cfg_dropout=False,
        speaker_mask=None,
    ):
        del conditioning_ids, timesteps, attention_mask, use_cfg_dropout
        self.references.append(speaker_latent)
        self.masks.append(speaker_mask)
        return torch.zeros_like(latents)

    def forward_with_cfg(
        self,
        latents,
        conditioning_ids,
        timesteps,
        *,
        speaker_latent=None,
        speaker_mask=None,
        **kwargs,
    ):
        del conditioning_ids, timesteps, kwargs
        self.cfg_calls += 1
        self.references.append(speaker_latent)
        self.masks.append(speaker_mask)
        return torch.zeros_like(latents)


class ODESpeakerConditioningTest(unittest.TestCase):
    def test_reference_reaches_every_solver_without_cfg(self):
        for solver, expected_calls in (
            ("euler", 1),
            ("midpoint", 2),
            ("heun", 2),
            ("rk4", 4),
        ):
            with self.subTest(solver=solver):
                model = RecordingModel()
                reference = torch.ones(1, 2, 4)
                ODESolver.sample(
                    model=model,
                    conditioning_ids=torch.ones(1, 2, dtype=torch.long),
                    num_steps=1,
                    latent_shape=(1, 2, 2),
                    solver=solver,
                    cfg_scale=1.0,
                    speaker_latent=reference,
                    device=torch.device("cpu"),
                )

                self.assertEqual(len(model.references), expected_calls)
                self.assertTrue(all(item is reference for item in model.references))

    def test_reference_reaches_cfg_path(self):
        model = RecordingModel()
        reference = torch.ones(1, 2, 4)
        ODESolver.sample(
            model=model,
            conditioning_ids=torch.ones(1, 2, dtype=torch.long),
            num_steps=1,
            latent_shape=(1, 2, 2),
            solver="euler",
            cfg_scale=2.0,
            cfg_min_t=0.0,
            cfg_max_t=1.0,
            speaker_latent=reference,
            device=torch.device("cpu"),
        )

        self.assertEqual(model.references, [reference])

    def test_invalid_reference_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "speaker_latent must have shape"):
            ODESolver.sample(
                model=RecordingModel(),
                conditioning_ids=torch.ones(1, 2, dtype=torch.long),
                num_steps=1,
                latent_shape=(1, 2, 2),
                speaker_latent=torch.ones(2, 4),
                device=torch.device("cpu"),
            )

    def test_empty_and_nonfinite_references_are_rejected(self):
        common = {
            "model": RecordingModel(),
            "conditioning_ids": torch.ones(1, 2, dtype=torch.long),
            "num_steps": 1,
            "latent_shape": (1, 2, 2),
            "device": torch.device("cpu"),
        }
        with self.assertRaisesRegex(ValueError, "at least one frame"):
            ODESolver.sample(
                **common,
                speaker_latent=torch.empty(1, 2, 0),
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            ODESolver.sample(
                **common,
                speaker_latent=torch.full((1, 2, 1), torch.nan),
            )

    def test_speaker_mask_reaches_model(self):
        model = RecordingModel()
        reference = torch.ones(1, 2, 4)
        mask = torch.tensor([[True, False]])
        ODESolver.sample(
            model=model,
            conditioning_ids=torch.ones(1, 2, dtype=torch.long),
            num_steps=1,
            latent_shape=(1, 2, 2),
            cfg_scale=1.0,
            speaker_latent=reference,
            speaker_mask=mask,
            device=torch.device("cpu"),
        )

        self.assertEqual(model.masks, [mask])

    def test_rk4_applies_cfg_per_substage_time(self):
        model = RecordingModel()
        ODESolver.sample(
            model=model,
            conditioning_ids=torch.ones(1, 2, dtype=torch.long),
            num_steps=1,
            latent_shape=(1, 2, 2),
            solver="rk4",
            cfg_scale=2.0,
            cfg_min_t=0.4,
            cfg_max_t=0.6,
            device=torch.device("cpu"),
        )

        self.assertEqual(model.cfg_calls, 2)

    def test_midpoint_applies_cfg_at_the_half_step(self):
        model = RecordingModel()
        ODESolver.sample(
            model=model,
            conditioning_ids=torch.ones(1, 2, dtype=torch.long),
            num_steps=1,
            latent_shape=(1, 2, 2),
            solver="midpoint",
            cfg_scale=2.0,
            cfg_min_t=0.4,
            cfg_max_t=0.6,
            device=torch.device("cpu"),
        )

        self.assertEqual(model.cfg_calls, 1)

    def test_euler_does_not_extract_tensor_scalars_on_the_host(self):
        with patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("Euler must not synchronize through Tensor.item()"),
        ):
            result = ODESolver.sample(
                model=RecordingModel(),
                conditioning_ids=torch.ones(1, 2, dtype=torch.long),
                num_steps=2,
                latent_shape=(1, 2, 2),
                solver="euler",
                cfg_scale=1.0,
                target_latent_std=1.0,
                device=torch.device("cpu"),
            )

        self.assertEqual(tuple(result.shape), (1, 2, 2))


if __name__ == "__main__":
    unittest.main()
