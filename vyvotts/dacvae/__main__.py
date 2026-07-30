"""Inspect the DACVAE backend available to Vyvo Turbo."""

import argparse

from .loader import DACVAE_BACKENDS, get_dacvae_class, resolve_dacvae_backend


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check which DACVAE implementation Vyvo Turbo will use."
    )
    parser.add_argument(
        "--backend",
        choices=DACVAE_BACKENDS,
        default="auto",
        help="DACVAE backend to inspect (default: auto).",
    )
    args = parser.parse_args()

    backend = resolve_dacvae_backend(args.backend)
    dacvae_class = get_dacvae_class(backend)
    print(f"backend={backend}")
    print(f"class={dacvae_class.__module__}.{dacvae_class.__name__}")


if __name__ == "__main__":
    main()
