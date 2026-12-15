"""Additional regression tests for I3 GPU-memory accounting.

These tests exercise BraidLM's own hardware.py using deterministic driver
outputs and temporary sysfs trees; they do not require physical GPU hardware.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hardware  # noqa: E402

GiB = hardware.GiB
MiB = hardware.MiB


class Completed:
    def __init__(self, stdout: str, returncode: int = 0):
        self.stdout = stdout
        self.returncode = returncode


def test_driver_reported_free_vram_is_used_for_budget():
    h = hardware.Hardware(32 * GiB, 16 * GiB,
                         [hardware.Gpu("GPU", 8 * GiB, 5 * GiB)])
    assert h.accel_budget() == 5 * GiB


def test_unknown_free_vram_uses_nominal_capacity_and_discloses_uncertainty():
    h = hardware.Hardware(32 * GiB, 16 * GiB,
                         [hardware.Gpu("GPU", 8 * GiB, None)])
    assert h.accel_budget() == 8 * GiB
    assert "free VRAM unavailable" in h.describe()


def test_zero_free_vram_is_not_confused_with_unknown():
    h = hardware.Hardware(32 * GiB, 16 * GiB,
                         [hardware.Gpu("GPU", 8 * GiB, 0)])
    assert h.accel_budget() == 0


def test_multiple_devices_sum_reported_free_vram():
    h = hardware.Hardware(64 * GiB, 32 * GiB,
                         [hardware.Gpu("GPU A", 8 * GiB, 3 * GiB),
                          hardware.Gpu("GPU B", 16 * GiB, 7 * GiB)])
    assert h.accel_budget() == 10 * GiB


def test_amdgpu_sysfs_calculates_free_from_total_minus_used(tmp_path):
    device = tmp_path / "card0" / "device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_total").write_text(str(8 * GiB))
    (device / "mem_info_vram_used").write_text(str(3 * GiB))
    found = hardware._amdgpu_sysfs(str(tmp_path))
    assert len(found) == 1
    assert found[0].total == 8 * GiB
    assert found[0].free == 5 * GiB


def test_amdgpu_sysfs_marks_free_unknown_when_driver_file_is_absent(tmp_path):
    device = tmp_path / "card0" / "device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_total").write_text(str(8 * GiB))
    found = hardware._amdgpu_sysfs(str(tmp_path))
    assert len(found) == 1
    assert found[0].total == 8 * GiB
    assert found[0].free is None


def test_nvidia_smi_parses_total_and_free_memory():
    def run(*args, **kwargs):
        return Completed("NVIDIA Example, 8192, 5120\n")
    found = hardware._nvidia(run)
    assert len(found) == 1
    assert found[0].total == 8192 * MiB
    assert found[0].free == 5120 * MiB


def test_nvidia_smi_keeps_unparseable_free_memory_unknown():
    def run(*args, **kwargs):
        return Completed("NVIDIA Example, 8192, N/A\n")
    found = hardware._nvidia(run)
    assert len(found) == 1
    assert found[0].total == 8192 * MiB
    assert found[0].free is None


def test_manual_vram_override_is_capacity_not_a_measurement(monkeypatch):
    monkeypatch.setattr(hardware, "_ram_windows", lambda: (16 * GiB, 8 * GiB))
    def run(*args, **kwargs):
        raise FileNotFoundError
    h = hardware.detect(run=run, plat="win32", env={"BRAIDLM_VRAM_GB": "8"})
    assert h.vram_total == 8 * GiB
    assert h.gpus[0].free is None
    assert "free memory not measured" in h.note
    assert h.accel_budget() == 8 * GiB
