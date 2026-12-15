"""Reproduce the six-row Qwen2.5 KV-cache fallback comparison."""
from __future__ import annotations
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hardware  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "kv_fallback_check.csv"
WEIGHTS = {
    ("Qwen2.5-0.5B", "Q4_K_M"): 491_000_000,
    ("Qwen2.5-0.5B", "Q5_K_M"): 522_000_000,
    ("Qwen2.5-0.5B", "Q8_0"): 676_000_000,
    ("Qwen2.5-1.5B", "Q4_K_M"): 1_120_000_000,
    ("Qwen2.5-1.5B", "Q5_K_M"): 1_290_000_000,
    ("Qwen2.5-1.5B", "Q8_0"): 1_890_000_000,
}


def test_kv_fallback_rows_are_reproduced_from_source_formula():
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    for row in rows:
        key = (row["model"], row["quantization"])
        fallback = hardware.fallback_kv_per_token(WEIGHTS[key])
        architectural = int(row["architecture_kv_bytes_per_token_fp16"])
        recorded = int(row["fallback_kv_bytes_per_token"])
        relative = (fallback / architectural - 1.0) * 100
        assert fallback == recorded
        assert fallback >= architectural
        assert round(relative, 2) == round(float(row["fallback_relative_error_pct"]), 2)
