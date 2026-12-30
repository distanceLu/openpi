"""HTTP inference for LIBERO evaluation with base or LoRA pi0.5 weights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel
import requests
import torch

from openpi.models import model as _model
from openpi.policies.libero_adapter import Pi05LiberoAdapter


class SampleRequest(BaseModel):
    observation: Any
    mode: str = "eval"
    return_values: bool = False


def _to_jsonable(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


@dataclass
class OpenPIServerClient:
    base_url: str = "http://127.0.0.1:8000"
    timeout: float = 600.0

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def sample(self, observation: Any, mode: str = "eval", return_values: bool = False) -> dict[str, Any]:
        payload = {"observation": _to_jsonable(observation), "mode": mode, "return_values": return_values}
        return self._request("POST", "/sample", json=payload)

    def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        response = requests.request(method, self.base_url + path, json=json, timeout=self.timeout)
        if not response.ok:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            raise requests.HTTPError(
                f"{response.status_code} Server Error for {response.url}: {detail}", response=response
            )
        return response.json()


def jsonable_observation_to_torch(observation: Any, device: torch.device) -> dict[str, Any]:
    if not isinstance(observation, dict):
        raise TypeError(f"Expected an observation object, got {type(observation)!r}")

    def convert(value: Any, dtype: torch.dtype | None = None) -> Any:
        if isinstance(value, dict):
            return {key: convert(item, dtype) for key, item in value.items()}
        if value is None:
            return None
        return torch.as_tensor(value, dtype=dtype, device=device)

    result = {
        "image": convert(observation.get("image"), torch.float32),
        "image_mask": convert(observation.get("image_mask"), torch.bool),
        "state": convert(observation.get("state"), torch.float32),
        "tokenized_prompt": convert(observation.get("tokenized_prompt"), torch.long),
        "tokenized_prompt_mask": convert(observation.get("tokenized_prompt_mask"), torch.bool),
        "token_ar_mask": convert(observation.get("token_ar_mask"), torch.long),
        "token_loss_mask": convert(observation.get("token_loss_mask"), torch.bool),
    }
    for key in ("image", "image_mask", "state"):
        if result[key] is None:
            raise ValueError(f"Serialized observation is missing required field {key!r}")
    if not isinstance(result["image"], dict) or set(result["image"]) != {
        "base_0_rgb",
        "left_wrist_0_rgb",
        "right_wrist_0_rgb",
    }:
        raise ValueError(f"Unexpected serialized image keys: {list(result['image']) if isinstance(result['image'], dict) else type(result['image'])}")
    if not isinstance(result["image_mask"], dict) or set(result["image_mask"]) != set(result["image"]):
        raise ValueError("image_mask keys must exactly match image keys")
    batch_size = result["state"].shape[0]
    if result["state"].shape != (batch_size, 32):
        raise ValueError(f"Expected normalized state [B, 32], got {tuple(result['state'].shape)}")
    for key, image in result["image"].items():
        if image.ndim != 4 or image.shape[0] != batch_size or image.shape[1] != 3:
            raise ValueError(f"Expected serialized image {key!r} as [B, 3, H, W], got {tuple(image.shape)}")
        if not torch.isfinite(image).all() or image.min() < -1.001 or image.max() > 1.001:
            raise ValueError(f"Serialized image {key!r} must be finite and scaled to [-1, 1]")
    if not torch.isfinite(result["state"]).all():
        raise ValueError("Serialized state contains NaN/Inf")
    if result["tokenized_prompt"] is None or result["tokenized_prompt_mask"] is None:
        raise ValueError("Serialized pi0.5 observation must include tokenized prompt and mask")
    if result["tokenized_prompt"].shape != result["tokenized_prompt_mask"].shape:
        raise ValueError("tokenized_prompt and tokenized_prompt_mask shapes must match")
    return result


def create_app(
    checkpoint_path: str | Path,
    reference_dir: str | Path,
    assets_dir: str | Path,
    device: str,
    num_denoise_steps: int,
    lora_adapter_path: Path | None = None,
) -> FastAPI:
    adapter = Pi05LiberoAdapter(
        checkpoint_path=checkpoint_path,
        lora_adapter_path=lora_adapter_path,
        reference_dir=reference_dir,
        assets_dir=assets_dir,
        device=device,
        checkpoint_uses_extra_delta_transform=False,
    )
    model = adapter.load_pi05_model_from_checkpoint()
    model.eval()
    model_device = next(model.parameters()).device
    app = FastAPI(title="PI0.5 LIBERO evaluation server")

    @app.get("/health")
    def health() -> dict[str, Any]:
        info = {
            "status": "ok",
            "inference": "native_sample_actions",
            "base_checkpoint": str(checkpoint_path),
            "num_denoise_steps": num_denoise_steps,
        }
        if lora_adapter_path is not None:
            path = lora_adapter_path
            info["sft_adapter"] = str(path / "adapter_model.safetensors" if path.is_dir() else path)
        return info

    @app.post("/sample")
    def sample(request: SampleRequest) -> dict[str, Any]:
        observation = _model.Observation.from_dict(jsonable_observation_to_torch(request.observation, model_device))
        with torch.inference_mode():
            actions = model.sample_actions(
                device=model_device,
                observation=observation,
                num_steps=num_denoise_steps,
            )
        if not torch.isfinite(actions).all():
            raise ValueError("Native PI0.5 sampler produced NaN/Inf actions")
        return {"action": actions.detach().cpu().float().tolist()}

    return app
