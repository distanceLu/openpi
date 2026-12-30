from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn
from fastapi import FastAPI

from openpi.serving.libero_eval import create_app


def _resolve_latest_adapter(path: Path) -> Path:
    if path.is_file():
        return path
    if (path / "adapter_model.safetensors").is_file():
        return path
    latest = path / "latest"
    if not latest.is_file():
        raise FileNotFoundError(f"No adapter or latest marker found under {path}")
    checkpoint = path / latest.read_text().strip()
    if not (checkpoint / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Latest SFT checkpoint is incomplete: {checkpoint}")
    return checkpoint


def create_eval_app(
    base_checkpoint: Path,
    sft_output_dir: Path,
    reference_dir: Path,
    assets_dir: Path,
    device: str,
    num_denoise_steps: int,
) -> FastAPI:
    return create_app(
        checkpoint_path=base_checkpoint,
        lora_adapter_path=_resolve_latest_adapter(sft_output_dir),
        reference_dir=reference_dir,
        assets_dir=assets_dir,
        device=device,
        num_denoise_steps=num_denoise_steps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve native PI0.5 inference with the latest SFT LoRA adapter")
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--sft-output-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-denoise-steps", type=int, default=10)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18001)
    args = parser.parse_args()
    if args.num_denoise_steps <= 0:
        raise ValueError("num-denoise-steps must be positive")
    app = create_eval_app(
        base_checkpoint=args.base_checkpoint,
        sft_output_dir=args.sft_output_dir,
        reference_dir=args.reference_dir,
        assets_dir=args.assets_dir,
        device=args.device,
        num_denoise_steps=args.num_denoise_steps,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
