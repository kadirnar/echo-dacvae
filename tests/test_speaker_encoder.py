"""Speaker encoder patch-layout regression tests."""

import unittest

import torch

from vyvotts.models.dit import SpeakerEncoder


class SpeakerEncoderTest(unittest.TestCase):
    def test_patches_group_adjacent_frames_for_every_channel(self):
        encoder = SpeakerEncoder(
            latent_size=2,
            patch_size=2,
            model_size=4,
            num_layers=0,
            num_heads=1,
            intermediate_size=4,
            norm_eps=1e-6,
        )
        with torch.no_grad():
            encoder.in_proj.weight.copy_(torch.eye(4))
            encoder.in_proj.bias.zero_()

        latent = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]])
        encoded = encoder(latent) * 6.0

        expected = torch.tensor([[[1.0, 2.0, 10.0, 20.0], [3.0, 4.0, 30.0, 40.0]]])
        torch.testing.assert_close(encoded, expected)

    def test_frame_count_must_align_to_patch_size(self):
        encoder = SpeakerEncoder(
            latent_size=2,
            patch_size=4,
            model_size=8,
            num_layers=0,
            num_heads=1,
            intermediate_size=8,
            norm_eps=1e-6,
        )

        with self.assertRaisesRegex(ValueError, "multiple of patch size"):
            encoder(torch.zeros(1, 2, 5))

    def test_masked_patch_cannot_influence_a_later_valid_patch(self):
        torch.manual_seed(1234)
        encoder = SpeakerEncoder(
            latent_size=1,
            patch_size=1,
            model_size=4,
            num_layers=1,
            num_heads=1,
            intermediate_size=8,
            norm_eps=1e-6,
        )
        mask = torch.tensor([[False, True]])
        original = encoder(torch.tensor([[[1.0, 2.0]]]), mask)
        changed_masked_patch = encoder(torch.tensor([[[1000.0, 2.0]]]), mask)

        torch.testing.assert_close(original[:, 1], changed_masked_patch[:, 1])

    def test_mask_shape_must_match_patch_count(self):
        encoder = SpeakerEncoder(
            latent_size=1,
            patch_size=1,
            model_size=4,
            num_layers=0,
            num_heads=1,
            intermediate_size=4,
            norm_eps=1e-6,
        )
        with self.assertRaisesRegex(ValueError, "Speaker mask must have shape"):
            encoder(torch.ones(1, 1, 2), torch.ones(1, 1, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
