"""Evaluate whether a generated WAV contains intelligible requested speech."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from vyvotts.quality import evaluate_audio_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--text", required=True, help="Expected transcript")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--maximum-wer", type=float, default=0.35)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = evaluate_audio_file(
        args.audio,
        args.text,
        device=args.device,
        maximum_wer=args.maximum_wer,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
