"""Deterministic classification scenario for the 8-GB Celeron N4020 profile.

This is an algorithm/profile test, not a physical model-load benchmark.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hardware  # noqa: E402

G = hardware.GiB


def test_n4020_eight_gib_profile_budget_is_4_8_gib():
    profile = hardware.Hardware(8 * G, 4 * G, [])
    assert profile.ram_budget() == int(4.8 * G)


def test_qwen_small_variants_fit_cpu_budget_but_7b_and_14b_do_not():
    profile = hardware.Hardware(8 * G, 4 * G, [])
    small_weights = [491_000_000, 522_000_000, 676_000_000,
                     1_120_000_000, 1_290_000_000, 1_890_000_000]
    large_weights = [4_680_000_000, 5_440_000_000, 8_100_000_000,
                     8_990_000_000, 10_520_000_000, 15_710_000_000]
    assert all(hardware.classify(w, profile).level == "cpu" for w in small_weights)
    assert all(hardware.classify(w, profile).level == "no" for w in large_weights)
