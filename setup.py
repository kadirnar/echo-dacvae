from setuptools import setup, find_packages

setup(
    name="vyvotts",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch",
        "transformers",
        "datasets==3.4.1",
        "wandb",
        "accelerate",
        "liger_kernel",
        "tiktoken",
        "einops",
        "rotary-embedding-torch",
        "soundfile",
        "librosa",
        "torchaudio",
        "torchcodec",
        "descript-audiotools>=0.7.2",
    ],
    python_requires=">=3.8",
)
