"""AMD GPU support: ROCm device reporting, CPU-fallback warning, Windows detection.

Uses stand-in torch modules; no AMD hardware was available, so this checks BraidLM's
logic, not that a real Radeon card renders an image."""
import sys
import threading
import types

import pytest

import hardware
import imagegen
from test_additional_diffusers_stub import fakes, model, PNG  # noqa: F401  (reuse the fake torch/diffusers fixture)


class R:                                    # subprocess.run result stand-in
    def __init__(self, out, rc=0):
        self.stdout, self.returncode = out, rc


def test_amdgpu_sysfs_reports_driver_free_vram(tmp_path):
    card = tmp_path / "card0" / "device"
    card.mkdir(parents=True)
    (card / "mem_info_vram_total").write_text(str(8 * 1024 ** 3))
    (card / "mem_info_vram_used").write_text(str(3 * 1024 ** 3))
    gpus = hardware._amdgpu_sysfs(str(tmp_path))
    assert len(gpus) == 1
    assert gpus[0].total == 8 * 1024 ** 3
    assert gpus[0].free == 5 * 1024 ** 3


def test_windows_amd_is_listed_with_unknown_vram(monkeypatch):
    monkeypatch.delenv("BRAIDLM_VRAM_GB", raising=False)
    def run(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError
        if cmd[0] == "powershell":
            return R("AMD Radeon RX 7800 XT\nMicrosoft Basic Display Adapter\n")
        raise FileNotFoundError
    monkeypatch.setattr(hardware, "_ram_windows", lambda: (32 * 1024 ** 3, 20 * 1024 ** 3))
    hw = hardware.detect(run=run, plat="win32", env={})
    assert [g.name for g in hw.gpus] == ["AMD Radeon RX 7800 XT"] and hw.has_amd
    assert hw.vram_total == 0 and "BRAIDLM_VRAM_GB" in hw.note
    assert "VRAM unknown" in hw.describe()


def test_windows_manual_vram_override_still_wins(monkeypatch):
    run = lambda cmd, **kw: R("AMD Radeon RX 7800 XT\n") if cmd[0] == "powershell" else (_ for _ in ()).throw(FileNotFoundError())
    monkeypatch.setattr(hardware, "_ram_windows", lambda: (32 * 1024 ** 3, 20 * 1024 ** 3))
    hw = hardware.detect(run=run, plat="win32", env={"BRAIDLM_VRAM_GB": "16"})
    assert hw.vram_total == 16 * 1024 ** 3


def test_non_amd_windows_gpu_is_not_misreported(monkeypatch):
    run = lambda cmd, **kw: R("Intel(R) UHD Graphics\n") if cmd[0] == "powershell" else (_ for _ in ()).throw(FileNotFoundError())
    monkeypatch.setattr(hardware, "_ram_windows", lambda: (16 * 1024 ** 3, 8 * 1024 ** 3))
    assert hardware.detect(run=run, plat="win32", env={}).gpus == []


def test_powershell_failure_is_harmless(monkeypatch):
    def run(cmd, **kw):
        raise FileNotFoundError
    monkeypatch.setattr(hardware, "_ram_windows", lambda: (16 * 1024 ** 3, 8 * 1024 ** 3))
    assert hardware.detect(run=run, plat="win32", env={}).gpus == []


def _hw(name):
    return hardware.Hardware(16 * 1024 ** 3, 8 * 1024 ** 3, [hardware.Gpu(name, 0, 0)])


def test_rocm_build_is_reported_as_amd(fakes):
    torch = sys.modules["torch"]
    torch.cuda.is_available = lambda: True
    torch.cuda.is_bf16_supported = lambda: True
    torch.cuda.get_device_name = lambda i: "AMD Radeon RX 9070 XT"
    torch.version = types.SimpleNamespace(hip="7.2.1", cuda=None)
    backend, label, warn = imagegen.device_report(_hw("AMD Radeon RX 9070 XT"))
    assert backend == "rocm" and "AMD GPU (ROCm)" in label and "9070 XT" in label and warn == ""


def test_cuda_build_is_reported_as_nvidia(fakes):
    torch = sys.modules["torch"]
    torch.cuda.is_available = lambda: True
    torch.cuda.is_bf16_supported = lambda: False
    torch.cuda.get_device_name = lambda i: "RTX 4070"
    torch.version = types.SimpleNamespace(hip=None, cuda="12.4")
    assert imagegen.device_report(None)[0] == "cuda"


def test_cpu_only_torch_with_amd_gpu_warns_with_rocm_instructions(fakes):
    backend, label, warn = imagegen.device_report(_hw("AMD Radeon RX 7800 XT"))
    assert backend == "cpu" and "ROCm" in warn and "rocm.docs.amd.com" in warn


def test_cpu_only_torch_without_any_gpu_does_not_warn(fakes):
    assert imagegen.device_report(hardware.Hardware(8 * 1024 ** 3, 4 * 1024 ** 3))[2] == ""


def test_rocm_generation_uses_the_gpu_path(fakes, tmp_path):
    torch = sys.modules["torch"]
    torch.cuda.is_available = lambda: True
    torch.cuda.is_bf16_supported = lambda: True
    torch.cuda.mem_get_info = lambda: (20 * 1024 ** 3, 24 * 1024 ** 3)
    torch.version = types.SimpleNamespace(hip="7.2.1", cuda=None)
    imagegen.engine().generate(model(tmp_path), "a cat", lambda d, t: None, threading.Event())
    assert fakes["device"] == "cuda"                      # ROCm torch uses the 'cuda' device name


def test_worker_announces_device_and_warns_on_cpu_fallback(fakes, tmp_path, ollama):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from ollama_client import OllamaClient
    from worker import ImageWorker
    QApplication.instance() or QApplication([])
    w = ImageWorker(OllamaClient(ollama.url), model(tmp_path), "a cat", hw=_hw("AMD Radeon RX 7800 XT"))
    status, notes, done = [], [], []
    D = Qt.ConnectionType.DirectConnection
    w.status.connect(status.append, D); w.notice.connect(notes.append, D); w.done.connect(done.append, D)
    w.run()
    assert any("Image device: CPU" in x for x in status)
    assert notes and "ROCm" in notes[0] and done


def test_install_hint_mentions_amd():
    assert "ROCm" in imagegen.INSTALL_HINT and "rocm.docs.amd.com" in imagegen.INSTALL_HINT
