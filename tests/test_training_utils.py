"""Tests for shared training helpers."""

import unittest

import torch

from vyvotts.training_utils import (
    freeze_layers,
    resolve_duration_training_options,
    resolve_language_training_options,
    resolve_reference_language_training_options,
    resolve_speaker_training_options,
    validate_tts_dataset,
)


class TinyTrainingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dit = torch.nn.Module()
        self.dit.text_encoder = torch.nn.Linear(2, 2)
        self.dit.speaker_encoder = torch.nn.Linear(2, 2)
        self.dit.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])
        self.dit.out_proj = torch.nn.Linear(2, 2)


class FreezeLayersTest(unittest.TestCase):
    def test_freezes_requested_encoders_and_leading_dit_blocks(self):
        model = TinyTrainingModel()
        freeze_layers(
            model,
            {
                "freeze_text_encoder": True,
                "freeze_speaker_encoder": False,
                "freeze_first_n_layers": 2,
            },
        )

        states = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        self.assertFalse(states["dit.text_encoder.weight"])
        self.assertTrue(states["dit.speaker_encoder.weight"])
        self.assertFalse(states["dit.blocks.0.weight"])
        self.assertFalse(states["dit.blocks.1.weight"])
        self.assertTrue(states["dit.blocks.2.weight"])
        self.assertTrue(states["dit.out_proj.weight"])

    def test_negative_block_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            freeze_layers(TinyTrainingModel(), {"freeze_first_n_layers": -1})

    def test_speaker_encoder_is_trainable_by_default(self):
        model = TinyTrainingModel()
        freeze_layers(model, {})
        self.assertTrue(model.dit.speaker_encoder.weight.requires_grad)

    def test_speaker_training_options_reject_frozen_random_encoder(self):
        with self.assertRaisesRegex(ValueError, "from-scratch"):
            resolve_speaker_training_options(
                {
                    "use_speaker_conditioning": True,
                    "freeze_speaker_encoder": True,
                }
            )

    def test_speaker_initialization_requires_text_only_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "pretrained_checkpoint"):
            resolve_speaker_training_options(
                {
                    "use_speaker_conditioning": True,
                    "initialize_speaker_conditioning": True,
                }
            )

        self.assertEqual(
            resolve_speaker_training_options(
                {
                    "use_speaker_conditioning": True,
                    "initialize_speaker_conditioning": True,
                    "freeze_speaker_encoder": False,
                    "speaker_patch_size": 8,
                },
                pretrained_checkpoint="text-only.bin",
            ),
            (True, True, 8),
        )

    def test_duration_head_must_be_trained_and_explicitly_initialized(self):
        with self.assertRaisesRegex(ValueError, "positive duration_loss_weight"):
            resolve_duration_training_options(
                {"use_duration_predictor": True},
                use_speaker_conditioning=False,
            )
        with self.assertRaisesRegex(ValueError, "pretrained_checkpoint"):
            resolve_duration_training_options(
                {
                    "use_duration_predictor": True,
                    "initialize_duration_predictor": True,
                    "duration_loss_weight": 0.1,
                },
                use_speaker_conditioning=False,
            )

        options = resolve_duration_training_options(
            {
                "use_duration_predictor": True,
                "initialize_duration_predictor": True,
                "duration_predictor_hidden_size": 64,
                "duration_predictor_num_layers": 3,
                "duration_loss_weight": 0.2,
            },
            use_speaker_conditioning=False,
            pretrained_checkpoint="legacy.bin",
        )
        self.assertTrue(options.enabled)
        self.assertTrue(options.initialize)
        self.assertEqual((options.hidden_size, options.num_layers), (64, 3))

    def test_speaker_duration_requires_speaker_conditioning(self):
        with self.assertRaisesRegex(ValueError, "both duration and speaker"):
            resolve_duration_training_options(
                {
                    "use_duration_predictor": True,
                    "duration_predictor_use_speaker": True,
                    "duration_loss_weight": 0.1,
                },
                use_speaker_conditioning=False,
            )

    def test_speaker_training_requires_valid_references_in_every_row(self):
        rows = [
            {
                "latents": torch.zeros(2, 3),
                "conditioning_ids": [1],
            }
        ]

        with self.assertRaisesRegex(ValueError, "no speaker_latents column"):
            validate_tts_dataset(rows, latent_size=2, use_speaker_conditioning=True)

        rows[0]["speaker_latents"] = torch.zeros(2, 4)
        validate_tts_dataset(rows, latent_size=2, use_speaker_conditioning=True)

    def test_invalid_speaker_reference_is_rejected(self):
        rows = [
            {
                "latents": torch.zeros(2, 3),
                "conditioning_ids": [1],
                "speaker_latents": torch.empty(2, 0),
            }
        ]

        with self.assertRaisesRegex(ValueError, "invalid speaker_latents"):
            validate_tts_dataset(rows, latent_size=2, use_speaker_conditioning=True)

    def test_language_training_options_normalize_one_or_many_codes(self):
        self.assertEqual(
            resolve_language_training_options(
                {
                    "use_language_conditioning": True,
                    "supported_languages": "Turkish",
                }
            ),
            (True, False, ("tr",)),
        )
        self.assertEqual(
            resolve_language_training_options(
                {
                    "use_language_conditioning": True,
                    "supported_languages": ["en-US", "Spanish", "en"],
                }
            ),
            (True, False, ("en", "es")),
        )

    def test_language_initialization_requires_a_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "pretrained_checkpoint"):
            resolve_language_training_options(
                {
                    "use_language_conditioning": True,
                    "initialize_language_conditioning": True,
                }
            )

        with self.assertRaisesRegex(ValueError, "beyond English"):
            resolve_language_training_options({"supported_languages": ["en", "es"]})

    def test_language_training_validates_target_and_reference_independently(self):
        rows = [
            {
                "latents": torch.zeros(2, 3),
                "conditioning_ids": [1],
                "language": "es",
                "speaker_latents": torch.zeros(2, 4),
                "speaker_language": "en",
            }
        ]

        validate_tts_dataset(
            rows,
            latent_size=2,
            use_speaker_conditioning=True,
            use_language_conditioning=True,
            supported_languages=("en", "es"),
            supported_reference_languages=("en",),
        )
        with self.assertRaisesRegex(ValueError, "unsupported language"):
            validate_tts_dataset(
                rows,
                latent_size=2,
                use_speaker_conditioning=True,
                use_language_conditioning=True,
                supported_languages=("en",),
                supported_reference_languages=("en",),
            )

    def test_reference_language_options_require_explicit_conditioning(self):
        with self.assertRaisesRegex(ValueError, "both speaker and language"):
            resolve_reference_language_training_options(
                {"supported_reference_languages": ["en"]},
                use_speaker_conditioning=True,
                use_language_conditioning=False,
            )

        self.assertEqual(
            resolve_reference_language_training_options(
                {"supported_reference_languages": ["English", "Japanese"]},
                use_speaker_conditioning=True,
                use_language_conditioning=True,
            ),
            (("en", "ja"), False),
        )

    def test_strict_language_coverage_prevents_checkpoint_overclaiming(self):
        rows = [
            {
                "latents": torch.zeros(2, 3),
                "conditioning_ids": [1],
                "language": "es",
            }
        ]

        with self.assertRaisesRegex(ValueError, "target-language coverage"):
            validate_tts_dataset(
                rows,
                latent_size=2,
                use_speaker_conditioning=False,
                use_language_conditioning=True,
                supported_languages=("en", "es"),
                require_language_coverage=True,
            )

    def test_strict_reference_coverage_prevents_checkpoint_overclaiming(self):
        rows = [
            {
                "latents": torch.zeros(2, 3),
                "conditioning_ids": [1],
                "language": "es",
                "speaker_latents": torch.zeros(2, 4),
                "speaker_language": "en",
            }
        ]

        with self.assertRaisesRegex(ValueError, "reference-language coverage"):
            validate_tts_dataset(
                rows,
                latent_size=2,
                use_speaker_conditioning=True,
                use_language_conditioning=True,
                supported_languages=("es",),
                supported_reference_languages=("en", "ja"),
                require_language_coverage=True,
            )


if __name__ == "__main__":
    unittest.main()
