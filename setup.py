from pathlib import Path
from runpy import run_path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent
VERSION = run_path(ROOT / "vyvotts" / "_version.py")["__version__"]


def read_requirements() -> list[str]:
    """Return base dependencies from requirements.txt."""
    return [
        line
        for raw_line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if (line := raw_line.strip()) and not line.startswith("#")
    ]


setup(
    name="vyvotts",
    version=VERSION,
    description="Flow-matching text-to-speech toolkit using EchoDiT and DACVAE",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/Vyvo-Labs/Vyvo-Turbo",
    license="MIT",
    author="Vyvo Labs",
    author_email="kadir.nar@hotmail.com",
    packages=find_packages(),
    package_data={"vyvotts": ["configs/*.yaml"]},
    include_package_data=True,
    install_requires=read_requirements(),
    extras_require={
        "fast-dacvae": [
            "fast-dacvae @ "
            "git+https://github.com/kadirnar/fast-dacvae.git"
            "@406f2e5c803927ef18cc9bbe38d715e5417459b9"
        ],
    },
    python_requires=">=3.10",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
    ],
)
