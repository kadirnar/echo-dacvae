import audiotools

audiotools.ml.BaseModel.INTERN += ["dacvae.**"]
audiotools.ml.BaseModel.EXTERN += ["einops"]

from . import nn
from . import model
from .model import DACVAE

__version__ = "1.0.0"
__model_version__ = "latest"

__all__ = [
    "DACVAE",
    "model",
    "nn",
]
