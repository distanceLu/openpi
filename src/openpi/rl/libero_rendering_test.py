"""CPU-only checks for EGL device discovery and process isolation."""

import ctypes
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from openpi.rl import libero_rendering as rendering


GPU = "GPU-0b1bf914-f1ce-7d88-bbdb-c3c8b541f0ab"
BINDING = {"uuid": GPU, "pci": "0000:30:00.0", "egl_device_id": 1}


def test_discovery_without_drm(monkeypatch):
    def enumerate_devices(limit, devices, size):
        devices[0], devices[1], devices[2] = 100, 200, 300
        size._obj.value = 3
        return 1

    def query_binary(device, token, limit, data, size):
        assert token == 0x335C and limit == 16
        if device in (200, 300):
            ctypes.memmove(data, UUID(GPU[4:]).bytes, 16)
            size._obj.value = 16
        return 1

    procs = {
        "eglQueryDevicesEXT": enumerate_devices,
        "eglQueryDeviceStringEXT": lambda device, token: (
            b"EGL_NV_device_cuda EGL_EXT_device_persistent_id" if device != 300 else b"EGL_EXT_device_persistent_id"
        ),
        "eglQueryDeviceBinaryEXT": query_binary,
    }
    monkeypatch.setattr(rendering, "_egl_proc", lambda name, *args: procs[name])
    monkeypatch.setattr(rendering.subprocess, "check_output", lambda *a, **kw: f"{GPU}, 00000000:30:00.0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    assert rendering._discover(GPU) == BINDING


@pytest.mark.parametrize("identity", [{"pci": "0000:40:00.0"}, {"uuid": "GPU-other"}, {}])
def test_reject_unverified_card(monkeypatch, identity):
    monkeypatch.setattr(rendering, "_binding", lambda request: BINDING)
    options = rendering.worker_options("egl", "inference", GPU, 3, "python")
    variables = options["runtime_env"]["env_vars"]
    assert options["num_gpus"] == 0
    assert variables["CUDA_VISIBLE_DEVICES"] == ""
    assert variables["MUJOCO_EGL_DEVICE_ID"] == "1"
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    gl = Mock()
    gl.glGetString.side_effect = [b"NVIDIA", b"RTX"]
    monkeypatch.setitem(sys.modules, "OpenGL", SimpleNamespace(GL=gl))
    monkeypatch.setattr(rendering, "_active_identity", lambda: identity)
    with pytest.raises(RuntimeError, match="EGL"):
        rendering.verify_renderer(Mock())


@pytest.mark.parametrize("fail", [False, True])
def test_evaluation_restores_cuda_mask(monkeypatch, fail):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    monkeypatch.setattr(rendering, "_binding", lambda request: BINDING)
    monkeypatch.delitem(sys.modules, "robosuite.utils.binding_utils", raising=False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    original = __import__

    def import_module(name, *args, **kwargs):
        if name == "robosuite.utils.binding_utils":
            assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
            if fail:
                raise ImportError("simulator unavailable")
            return Mock()
        return original(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_module)
    for key in ("ACCERL_RENDER_BACKEND", "MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "ACCERL_RENDER_BINDING"):
        monkeypatch.delenv(key, raising=False)
    if fail:
        with pytest.raises(ImportError, match="simulator unavailable"):
            rendering.prepare_evaluation("egl", "inference", "cuda:0")
    else:
        rendering.prepare_evaluation("egl", "inference", "cuda:0")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_evaluation_rejects_late_bootstrap(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: True)))
    with pytest.raises(RuntimeError, match="before CUDA"):
        rendering.prepare_evaluation("egl", "inference", "cuda:0")


def test_reject_software_renderer(monkeypatch):
    monkeypatch.setenv("ACCERL_RENDER_BACKEND", "egl")
    gl = Mock()
    gl.glGetString.side_effect = [b"Mesa", b"llvmpipe"]
    monkeypatch.setitem(sys.modules, "OpenGL", SimpleNamespace(GL=gl))
    with pytest.raises(RuntimeError, match="NVIDIA"):
        rendering.verify_renderer(Mock())
