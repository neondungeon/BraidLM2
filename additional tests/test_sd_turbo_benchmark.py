"""Validate published SD-Turbo descriptive statistics against raw trials."""
from __future__ import annotations
import csv
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TRIALS = DATA / "sd_turbo_trials.csv"
SUMMARY = DATA / "sd_turbo_summary.csv"


def test_sd_turbo_summary_matches_five_raw_trials_per_configuration():
    with TRIALS.open(newline="", encoding="utf-8") as stream:
        trial_rows = list(csv.DictReader(stream))
    with SUMMARY.open(newline="", encoding="utf-8") as stream:
        expected_rows = list(csv.DictReader(stream))
    assert len(trial_rows) == 8
    assert len(expected_rows) == 8
    for raw, expected in zip(trial_rows, expected_rows):
        assert raw["machine"] == expected["machine"]
        assert raw["steps"] == expected["steps"]
        times = [float(raw[f"run_{i}"]) for i in range(1, 6)]
        mean = statistics.mean(times)
        median = statistics.median(times)
        sd = statistics.stdev(times)
        ifi = 100.0 / (1.0 + median / 10.0)
        throughput = 60.0 / mean
        # The markdown publishes trial times to 0.01 s; summary values were
        # computed from the underlying measurements before that rounding.
        tolerance = 0.06
        assert abs(round(mean, 2) - float(expected["mean_s"])) <= tolerance
        assert abs(round(median, 2) - float(expected["median_s"])) <= tolerance
        assert abs(round(sd, 2) - float(expected["sample_sd_s"])) <= tolerance
        assert abs(round(min(times), 2) - float(expected["min_s"])) <= 0.01
        assert abs(round(max(times), 2) - float(expected["max_s"])) <= 0.01
        assert abs(round(ifi, 2) - float(expected["ifi_10"])) <= tolerance
        assert abs(round(throughput, 2) - float(expected["images_per_min"])) <= tolerance
