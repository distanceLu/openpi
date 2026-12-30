"""Process-local LIBERO rendering configuration and NVIDIA EGL device checks."""

from __future__ import annotations

import ctypes as C
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import UUID


def _backend():
    return os.environ.get("ACCERL_RENDER_BACKEND", os.environ.get("MUJOCO_GL", "osmesa"))


def _render_gpu(value):
    if value == "inference":
        return value
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value):
        raise ValueError("Expected inference or a full NVIDIA GPU UUID (GPU-...)")
    return value


def add_render_arguments(parser):
    parser.add_argument("--render-backend", choices=("osmesa", "egl"), default=_backend())
    parser.add_argument(
        "--render-gpu", type=_render_gpu, default=os.environ.get("ACCERL_RENDER_GPU", "inference"),
        help="EGL device: inference GPU or a full physical NVIDIA GPU UUID (GPU-...)",
    )


def gpu_uuid(device="cuda:0"):
    """Resolve a CUDA ordinal in the calling process, including Ray's CUDA mask."""
    import torch

    value = str(torch.cuda.get_device_properties(device).uuid)
    return "GPU-" + str(UUID(value.removeprefix("GPU-")))


def _pci(value):
    match = re.fullmatch(r"([0-9a-f]{4,8}):([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", value.lower())
    if not match:
        raise ValueError(f"Invalid PCI address: {value}")
    return f"{int(match[1], 16):04x}:{match[2]}"


def _egl_proc(name, result, *args):
    from OpenGL import EGL

    address = EGL.eglGetProcAddress(name)
    if not address:
        raise RuntimeError(f"Missing EGL extension function {name}")
    return C.CFUNCTYPE(result, *args)(address)


def _device_identity(device):
    query = _egl_proc("eglQueryDeviceStringEXT", C.c_char_p, C.c_void_p, C.c_int)
    extensions = (query(device, 0x3055) or b"").split()  # EGL_EXTENSIONS
    # GLVND can enumerate both NVIDIA and Mesa devices for the same DRM node.
    if b"EGL_NV_device_cuda" not in extensions:
        return {}
    for extension, token in ((b"EGL_EXT_device_drm_render_node", 0x3377),
                             (b"EGL_EXT_device_drm", 0x3233)):
        if extension in extensions:
            node = query(device, token)
            if node:
                path = Path("/sys/class/drm") / Path(os.fsdecode(node)).name / "device"
                if path.exists():
                    return {"pci": _pci(path.resolve(strict=True).name)}
    # Headless nodes and containers can expose EGL without DRM device nodes.
    if b"EGL_EXT_device_persistent_id" in extensions:
        binary = _egl_proc(
            "eglQueryDeviceBinaryEXT", C.c_uint, C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.POINTER(C.c_int)
        )
        data = C.create_string_buffer(16)
        size = C.c_int()
        if binary(device, 0x335C, len(data), data, C.byref(size)) and size.value == len(data):  # EGL_DEVICE_UUID_EXT
            return {"uuid": "GPU-" + str(UUID(bytes=data.raw))}
    return {}


def _active_identity():
    from OpenGL import EGL

    query = _egl_proc("eglQueryDisplayAttribEXT", C.c_uint, C.c_void_p, C.c_int, C.POINTER(C.c_ssize_t))
    device = C.c_ssize_t()
    if not query(EGL.eglGetCurrentDisplay(), 0x322C, C.byref(device)) or not device.value:  # EGL_DEVICE_EXT
        raise RuntimeError("Cannot identify the current EGL display device")
    return _device_identity(device.value)


def _discover(request):
    # Run in a child so neither CUDA initialization nor EGL enumeration affects the caller.
    if request.startswith("cuda:"):
        request = gpu_uuid(request)
    if not request.startswith("GPU-"):
        raise ValueError("--render-gpu must be inference or a full GPU-... UUID")
    target = "GPU-" + str(UUID(request[4:]))
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    matches = []
    for row in inventory.splitlines():
        uuid, pci = (field.strip() for field in row.split(","))
        if uuid.lower() == target.lower():
            matches.append(_pci(pci))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one NVIDIA GPU with UUID {target}")
    pci = matches[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Match the order used by robosuite's mujoco.egl.egl_ext without creating
    # the default display on the first card as a side effect of importing mujoco.egl.
    query = _egl_proc("eglQueryDevicesEXT", C.c_uint, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int))
    devices = (C.c_void_p * 10)()  # MuJoCo 2.3.7's eglQueryDevicesEXT default
    count = C.c_int()
    if not query(len(devices), devices, C.byref(count)):
        raise RuntimeError("Cannot enumerate EGL devices")
    indices = []
    for index, device in enumerate(devices[:count.value]):
        identity = _device_identity(device)
        if identity.get("pci") == pci or identity.get("uuid") == target:
            indices.append(index)
    if len(indices) != 1:
        raise RuntimeError(f"Cannot match GPU {target} ({pci}) to one EGL device via DRM or UUID")
    return {"uuid": target, "pci": pci, "egl_device_id": indices[0]}


@lru_cache(maxsize=16)
def _binding(request):
    # Keep the EGL loader and CUDA discovery out of the driver.
    env = dict(os.environ, PYOPENGL_PLATFORM="egl", MUJOCO_GL="egl")
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    result = subprocess.run(
        [sys.executable, __file__, request], env=env, text=True, capture_output=True, timeout=40,
    )
    if result.returncode:
        raise RuntimeError(f"EGL device discovery failed for {request}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _variables(backend, request=None):
    if backend not in ("osmesa", "egl"):
        raise ValueError(f"Unsupported LIBERO renderer: {backend}")
    variables = {"ACCERL_RENDER_BACKEND": backend, "MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend}
    if backend == "egl":
        if not request:
            raise ValueError("EGL requires an inference GPU or an explicit --render-gpu GPU-... UUID")
        binding = _binding(request)
        variables["MUJOCO_EGL_DEVICE_ID"] = str(binding["egl_device_id"])
        variables["ACCERL_RENDER_BINDING"] = json.dumps(binding)
    return variables


def worker_options(backend, render_gpu, inference_uuid, worker_id, python):
    """Reserve CUDA resources for the model actors and select EGL only in the rollout."""
    request = inference_uuid if render_gpu == "inference" else _render_gpu(render_gpu)
    variables = _variables(backend, request)
    variables.update(
        CUDA_VISIBLE_DEVICES="",
        RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1",
        ACCERL_RENDER_WORKER=str(worker_id),
    )
    return {"num_gpus": 0, "runtime_env": {"py_executable": str(python), "env_vars": variables}}


def prepare_evaluation(backend, render_gpu, device):
    """Bootstrap EGL before the policy initializes CUDA. A CPU client needs an explicit UUID."""
    request = _render_gpu(render_gpu) if backend == "egl" else None
    if request == "inference":
        request = str(device) if device is not None else None
        if request == "cuda":
            request = "cuda:0"
        elif not request or not request.startswith("cuda:"):
            request = None
    if backend == "egl":
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            raise RuntimeError("Initialize LIBERO EGL before CUDA model setup")
        if "robosuite.utils.binding_utils" in sys.modules:
            raise RuntimeError("Initialize LIBERO EGL before importing robosuite")
    variables = _variables(backend, request)
    os.environ.update(variables)
    if backend == "osmesa":
        os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
        os.environ.pop("ACCERL_RENDER_BINDING", None)
        return

    # robosuite 1.4 compares the EGL ordinal to the CUDA mask at import time.
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import robosuite.utils.binding_utils  # noqa: F401
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def prepare_environment():
    """Run before the first import of LIBERO, robosuite or PyOpenGL."""
    backend = _backend()
    if backend == "osmesa":
        prepare_evaluation(backend, "inference", None)
    elif backend == "egl":
        binding = json.loads(os.environ.get("ACCERL_RENDER_BINDING", "null"))
        selector = os.environ.get("MUJOCO_EGL_DEVICE_ID")
        if not selector or not selector.isdigit():
            raise RuntimeError("EGL requires a resolved MUJOCO_EGL_DEVICE_ID before environment creation")
        if binding and str(binding["egl_device_id"]) != selector:
            raise RuntimeError("EGL selector differs from the requested GPU binding")
        if "ACCERL_RENDER_WORKER" in os.environ and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Rollout workers must hide CUDA when using EGL")
        os.environ.update(MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    else:
        raise ValueError(f"Unsupported LIBERO renderer: {backend}")
    return backend


def verify_renderer(env):
    """Check the actual offscreen context, including its physical card, after construction."""
    backend = _backend()
    receipt = {"backend": backend, "physics": "cpu", "requested": None, "actual": None}
    if backend == "osmesa":
        return receipt

    from OpenGL import GL

    env.sim._render_context_offscreen.gl_ctx.make_current()
    vendor = GL.glGetString(GL.GL_VENDOR).decode()
    renderer = GL.glGetString(GL.GL_RENDERER).decode()
    if "nvidia" not in vendor.lower() or any(s in renderer.lower() for s in ("llvmpipe", "softpipe", "software")):
        raise RuntimeError(f"Expected hardware NVIDIA EGL, got {vendor} / {renderer}")
    binding = json.loads(os.environ.get("ACCERL_RENDER_BINDING", "null"))
    identity = _active_identity()
    if not identity:
        raise RuntimeError("Cannot verify EGL device by PCI address or UUID")
    if binding and any(binding[key] != value for key, value in identity.items()):
        raise RuntimeError(f"Active EGL card {identity} differs from requested {binding}")
    receipt.update(requested=binding, actual={"vendor": vendor, "renderer": renderer, **identity})
    return receipt


if __name__ == "__main__":
    print(json.dumps(_discover(sys.argv[1])))
