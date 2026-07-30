"""Tests for DACVAE backend selection and metadata-aware loading."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def load_backend_module():
    module_path = Path(__file__).parents[1] / "vyvotts" / "dacvae" / "loader.py"
    spec = importlib.util.spec_from_file_location("vyvotts_dacvae_loader_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


loader = load_backend_module()

MODEL_KWARGS = {
    "encoder_dim": 64,
    "encoder_rates": [2, 8, 10, 12],
    "latent_dim": 1024,
    "decoder_dim": 1536,
    "decoder_rates": [12, 10, 8, 2],
    "n_codebooks": 16,
    "codebook_size": 1024,
    "codebook_dim": 128,
    "quantizer_dropout": False,
    "sample_rate": 48000,
}


class FakeFastDACVAE:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.hop_length = 1920
        self.quantizer = types.SimpleNamespace(out_proj=types.SimpleNamespace(in_channels=128))
        self.loaded_state_dict = None
        self.metadata = None

    def load_state_dict(self, state_dict, strict):
        self.loaded_state_dict = state_dict
        self.strict = strict


class DACVAELoaderTest(unittest.TestCase):
    def test_invalid_backend_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "Unknown DACVAE backend"):
            loader.resolve_dacvae_backend("unknown")

    def test_auto_falls_back_to_bundled(self):
        with patch.object(loader, "is_fast_dacvae_available", return_value=False):
            self.assertEqual(loader.resolve_dacvae_backend("auto"), "bundled")

    def test_fast_backend_rejects_conflicting_dacvae_namespace(self):
        official_dacvae = types.SimpleNamespace(DACVAE=object)
        with (
            patch.object(loader, "is_fast_dacvae_available", return_value=True),
            patch.object(loader, "import_module", return_value=official_dacvae),
            self.assertRaisesRegex(ImportError, "not provided by fast-dacvae"),
        ):
            loader.get_dacvae_class("fast")

    def test_fast_loader_uses_checkpoint_metadata_and_strict_weights(self):
        artifact = {
            "state_dict": {"encoder.weight": object()},
            "metadata": {"kwargs": MODEL_KWARGS},
        }
        fake_torch = types.SimpleNamespace(
            load=lambda *args, **kwargs: artifact,
        )

        with (
            patch.object(
                loader,
                "_resolve_fast_checkpoint",
                return_value=Path("weights.pth"),
            ),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            model = loader._load_fast_dacvae(FakeFastDACVAE, "owner/model")

        self.assertEqual(model.kwargs, MODEL_KWARGS)
        self.assertTrue(model.strict)
        self.assertEqual(model.loaded_state_dict, artifact["state_dict"])

    def test_fast_loader_rejects_missing_metadata(self):
        artifact = {"state_dict": {"encoder.weight": object()}}
        fake_torch = types.SimpleNamespace(
            load=lambda *args, **kwargs: artifact,
        )

        with (
            patch.object(
                loader,
                "_resolve_fast_checkpoint",
                return_value=Path("weights.pth"),
            ),
            patch.dict(sys.modules, {"torch": fake_torch}),
            self.assertRaisesRegex(ValueError, "metadata.kwargs is missing"),
        ):
            loader._load_fast_dacvae(FakeFastDACVAE, "owner/model")

    def test_expected_latent_size_rejects_mismatch(self):
        fake_backend = types.SimpleNamespace(load=lambda path: FakeFastDACVAE())

        with (
            patch.object(loader, "get_dacvae_class", return_value=fake_backend),
            self.assertRaisesRegex(ValueError, "latent width does not match"),
        ):
            loader.load_dacvae(
                "checkpoint.pth",
                backend="bundled",
                expected_latent_size=64,
                verbose=False,
            )


if __name__ == "__main__":
    unittest.main()
