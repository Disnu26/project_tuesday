"""Windows and NVIDIA resource snapshots for model admission."""

import ctypes
import subprocess
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass

MIB = 1024 * 1024
MIN_RAM_MIB = 3072
VRAM_HEADROOM_MIB = 1024


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.DWORD),
        ("load", wintypes.DWORD),
        ("total_physical", ctypes.c_uint64),
        ("available_physical", ctypes.c_uint64),
        ("total_page_file", ctypes.c_uint64),
        ("available_page_file", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("available_virtual", ctypes.c_uint64),
        ("available_extended_virtual", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class ResourceSnapshot:
    available_ram_mib: int | None
    free_vram_mib: int | None

    def admits(self, model_budget_mib: int) -> bool:
        return (
            self.available_ram_mib is not None
            and self.available_ram_mib >= MIN_RAM_MIB
            and self.free_vram_mib is not None
            and self.free_vram_mib >= model_budget_mib + VRAM_HEADROOM_MIB
        )


def snapshot() -> ResourceSnapshot:
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    ram = None
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        ram = status.available_physical // MIB

    vram = None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        # The initial target has one NVIDIA GPU. Do not guess its index on other systems.
        vram = int(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return ResourceSnapshot(ram, vram)


@contextmanager
def session_lease(name: str):
    """Hold a named lease within this Windows session."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    ctypes.set_last_error(0)
    handle = kernel.CreateMutexW(None, False, "Local\\" + name)
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        # The named object exists for the lifetime of its open handles.
        yield error != 183  # ERROR_ALREADY_EXISTS
    finally:
        kernel.CloseHandle(handle)


def inference_lease():
    return session_lease("ProjectTuesdayInference")
