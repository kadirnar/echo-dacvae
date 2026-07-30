import audiotools

from . import model, nn
from .loader import (
    DACVAE_BACKENDS,
    DEFAULT_DACVAE_BACKEND,
    DACVAEBackend,
    get_dacvae_class,
    is_fast_dacvae_available,
    load_dacvae,
    resolve_dacvae_backend,
)
from .model import DACVAE

audiotools.ml.BaseModel.INTERN += ["dacvae.**"]
audiotools.ml.BaseModel.EXTERN += ["einops"]

__version__ = "1.0.0"
__model_version__ = "latest"

__all__ = [
    "DACVAE_BACKENDS",
    "DEFAULT_DACVAE_BACKEND",
    "DACVAE",
    "DACVAEBackend",
    "get_dacvae_class",
    "is_fast_dacvae_available",
    "load_dacvae",
    "model",
    "nn",
    "resolve_dacvae_backend",
]
