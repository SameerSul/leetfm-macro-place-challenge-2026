"""Compile placement kernels once per device, using PyTorch's active stream."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch

try:
    from cuda.bindings import driver, nvrtc
except (ImportError, OSError):
    driver = None


@lru_cache(None)
def _architecture(device):
    if device.type != "cuda" or driver is None:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    try:
        supported = _check(nvrtc.nvrtcGetSupportedArchs())
    except (OSError, RuntimeError, AttributeError):
        return None
    return max((a for a in supported if 70 <= a <= 10 * major + minor), default=None)


def available(device):
    return _architecture(device) is not None


class CudaReplay:
    """Warm up once and capture a single tensor result with fixed device addresses."""

    def __init__(self, device):
        self.device = device
        self.stream = None
        self.graph = None

    def run(self, fn, *args):
        if self.graph is None:
            current = torch.cuda.current_stream(self.device)
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=self.device)
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    result = fn(*args)
                current.wait_stream(self.stream)
                result.record_stream(current)
                return result
            # Capture bookkeeping shares RNG state across inference and ordinary callers.
            with torch.cuda.stream(self.stream), torch.inference_mode(False), torch.no_grad():
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    self.result = fn(*args)
                finally:
                    graph.capture_end()
            self.graph = graph
        self.graph.replay()
        return self.result


def _check(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA placement kernel failed: {status!r}")
    return values[0] if values else None


@lru_cache(None)
def _module(source, device):
    code = Path(source).read_bytes()
    program = _check(nvrtc.nvrtcCreateProgram(code, b"placement.cu", 0, [], []))
    try:
        arch = _architecture(device)
        flags = [f"--gpu-architecture=compute_{arch}".encode(), b"--fmad=false"]
        if int(nvrtc.nvrtcCompileProgram(program, len(flags), flags)[0]):
            log = bytearray(_check(nvrtc.nvrtcGetProgramLogSize(program)))
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode())
        ptx = bytearray(_check(nvrtc.nvrtcGetPTXSize(program)))
        _check(nvrtc.nvrtcGetPTX(program, ptx))
        return _check(driver.cuModuleLoadData(bytes(ptx)))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))


@lru_cache(None)
def _function(source, device, name):
    return _check(driver.cuModuleGetFunction(_module(source, device), name.encode()))


def launch(source, name, blocks, threads, *args):
    """Tensor pointers, 32-bit counts and double precision scalar parameters."""
    if not blocks:
        return
    device = args[0].device
    values, types = [], []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.device != device or not arg.is_contiguous():
                raise ValueError("kernel arrays must be contiguous on a single device")
            values.append(arg.data_ptr())
            types.append(ctypes.c_void_p)
        elif isinstance(arg, int):
            values.append(arg)
            types.append(ctypes.c_int)
        else:
            values.append(float(arg))
            types.append(ctypes.c_double)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        _check(
            driver.cuLaunchKernel(
                _function(source, device, name),
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream,
                (tuple(values), tuple(types)),
                0,
            )
        )
