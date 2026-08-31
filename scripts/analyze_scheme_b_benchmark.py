#!/usr/bin/env python3
"""Summarize Scheme-B training speed and one-second nvidia-smi samples."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median


STEP_RE = re.compile(
    r"(?P<month>\d{2})/(?P<day>\d{2}) \[(?P<time>\d{2}:\d{2}:\d{2})\]"
    r".*?epoch=(?P<epoch>\d+) step=(?P<step>\d+)/(?P<max_steps>\d+)"
)
START_RE = re.compile(
    r"(?P<month>\d{2})/(?P<day>\d{2}) \[(?P<time>\d{2}:\d{2}:\d{2})\]"
    r".*?Starting training with"
)
ANY_TIMESTAMP_RE = re.compile(
    r"(?P<month>\d{2})/(?P<day>\d{2}) \[(?P<time>\d{2}:\d{2}:\d{2})\]"
)
SPEED_RE = re.compile(
    r"speed=(?P<step_s>[0-9.]+) step/s, (?P<sample_s>[0-9.]+) samples/s"
)
PEAK_RE = re.compile(r"peak=(?P<allocated>[0-9.]+)/(?P<reserved>[0-9.]+) GiB")


@dataclass
class StepRecord:
    timestamp: datetime
    step: int
    max_steps: int
    reported_step_s: float | None = None
    reported_sample_s: float | None = None
    peak_allocated_gib: float | None = None
    peak_reserved_gib: float | None = None


@dataclass
class GpuRecord:
    timestamp: datetime
    index: int
    memory_mib: float
    utilization: float
    power_w: float
    temperature_c: float
    sm_clock_mhz: float
    memory_clock_mhz: float


def _rich_timestamp(match: re.Match[str], year: int) -> datetime:
    return datetime.strptime(
        f"{year}/{match.group('month')}/{match.group('day')} {match.group('time')}",
        "%Y/%m/%d %H:%M:%S",
    )


def parse_training_log(path: Path, year: int) -> tuple[datetime | None, list[StepRecord]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start: datetime | None = None
    latest_timestamp: datetime | None = None
    records: list[StepRecord] = []
    for index, line in enumerate(lines):
        if timestamp_match := ANY_TIMESTAMP_RE.search(line):
            latest_timestamp = _rich_timestamp(timestamp_match, year)
        if start is None and (match := START_RE.search(line)):
            start = _rich_timestamp(match, year)
        elif start is None and "Starting training with" in line:
            # Rich suppresses repeated timestamps for adjacent log records.
            start = latest_timestamp
        match = STEP_RE.search(line)
        if match is None:
            continue
        context = " ".join(lines[index : index + 12])
        speed_match = SPEED_RE.search(context)
        peak_match = PEAK_RE.search(context)
        records.append(
            StepRecord(
                timestamp=_rich_timestamp(match, year),
                step=int(match.group("step")),
                max_steps=int(match.group("max_steps")),
                reported_step_s=(
                    float(speed_match.group("step_s")) if speed_match else None
                ),
                reported_sample_s=(
                    float(speed_match.group("sample_s")) if speed_match else None
                ),
                peak_allocated_gib=(
                    float(peak_match.group("allocated")) if peak_match else None
                ),
                peak_reserved_gib=(
                    float(peak_match.group("reserved")) if peak_match else None
                ),
            )
        )
    return start, records


def _number(value: str) -> float:
    match = re.search(r"[-+]?[0-9]*\.?[0-9]+", value)
    if match is None:
        raise ValueError(f"no number in {value!r}")
    return float(match.group(0))


def parse_gpu_log(path: Path) -> list[GpuRecord]:
    records: list[GpuRecord] = []
    with path.open(encoding="utf-8", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) < 9:
                continue
            try:
                records.append(
                    GpuRecord(
                        timestamp=datetime.strptime(
                            row[0].strip(), "%Y/%m/%d %H:%M:%S.%f"
                        ),
                        index=int(row[1].strip()),
                        memory_mib=_number(row[2]),
                        utilization=_number(row[3]),
                        power_w=_number(row[5]),
                        temperature_c=_number(row[6]),
                        sm_clock_mhz=_number(row[7]),
                        memory_clock_mhz=_number(row[8]),
                    )
                )
            except (ValueError, IndexError):
                # Ignore a header, an unsupported field, or the final partial row.
                continue
    return records


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def summarize(
    train_log: Path,
    gpu_log: Path,
    *,
    year: int,
    global_batch: int,
) -> str:
    training_start, steps = parse_training_log(train_log, year)
    gpu = parse_gpu_log(gpu_log)
    lines = [f"# Benchmark summary: {train_log.parent.name}", ""]
    lines.append(f"- Training log: `{train_log}`")
    lines.append(f"- GPU log: `{gpu_log}`")
    lines.append(f"- Global batch per optimizer step: {global_batch}")
    lines.append(
        f"- Training loop start: {training_start.isoformat(sep=' ') if training_start else 'n/a'}"
    )
    lines.append("")

    lines.extend(
        [
            "## Optimizer-step timing",
            "",
            "| Window | Seconds | Seconds/step | Step/s | Samples/s |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    if training_start is not None and steps:
        elapsed = (steps[0].timestamp - training_start).total_seconds()
        seconds_per_step = elapsed / steps[0].step
        lines.append(
            f"| start→{steps[0].step} | {elapsed:.1f} | {seconds_per_step:.3f} | "
            f"{1.0 / seconds_per_step:.5f} | {global_batch / seconds_per_step:.3f} |"
        )
    for previous, current in zip(steps, steps[1:]):
        delta_steps = current.step - previous.step
        elapsed = (current.timestamp - previous.timestamp).total_seconds()
        if delta_steps <= 0 or elapsed <= 0:
            continue
        seconds_per_step = elapsed / delta_steps
        lines.append(
            f"| {previous.step}→{current.step} | {elapsed:.1f} | "
            f"{seconds_per_step:.3f} | {1.0 / seconds_per_step:.5f} | "
            f"{global_batch / seconds_per_step:.3f} |"
        )
    if len(steps) >= 2:
        elapsed = (steps[-1].timestamp - steps[0].timestamp).total_seconds()
        delta_steps = steps[-1].step - steps[0].step
        seconds_per_step = elapsed / delta_steps
        lines.append(
            f"| **steady {steps[0].step}→{steps[-1].step}** | **{elapsed:.1f}** | "
            f"**{seconds_per_step:.3f}** | **{1.0 / seconds_per_step:.5f}** | "
            f"**{global_batch / seconds_per_step:.3f}** |"
        )
    if not steps:
        lines.append("| no completed log interval | n/a | n/a | n/a | n/a |")
    lines.append("")

    if steps:
        last = steps[-1]
        lines.extend(
            [
                f"Trainer cumulative report at step {last.step}: "
                f"{fmt(last.reported_step_s, 5)} step/s, "
                f"{fmt(last.reported_sample_s)} samples/s, "
                f"peak allocated/reserved "
                f"{fmt(last.peak_allocated_gib, 2)}/{fmt(last.peak_reserved_gib, 2)} GiB.",
                "",
            ]
        )

    window_start = training_start
    window_end = steps[-1].timestamp if steps else None
    if window_start is not None:
        gpu = [record for record in gpu if record.timestamp >= window_start]
    if window_end is not None:
        gpu = [record for record in gpu if record.timestamp <= window_end]
    grouped: dict[int, list[GpuRecord]] = defaultdict(list)
    for record in gpu:
        grouped[record.index].append(record)

    lines.extend(
        [
            "## GPU samples during measured training window",
            "",
            "| GPU | Samples | Util mean/p10/p50 | ≥95% util | Memory mean/peak GiB | Power mean/p90 W | SM clock mean MHz |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index in sorted(grouped):
        records = grouped[index]
        utils = [record.utilization for record in records]
        memory_gib = [record.memory_mib / 1024.0 for record in records]
        power = [record.power_w for record in records]
        sm_clock = [record.sm_clock_mhz for record in records]
        high_util = 100.0 * sum(value >= 95.0 for value in utils) / len(utils)
        lines.append(
            f"| {index} | {len(records)} | {mean(utils):.1f}/{percentile(utils, 0.1):.0f}/{median(utils):.0f} | "
            f"{high_util:.1f}% | {mean(memory_gib):.2f}/{max(memory_gib):.2f} | "
            f"{mean(power):.1f}/{percentile(power, 0.9):.1f} | {mean(sm_clock):.0f} |"
        )
    if not grouped:
        lines.append("| n/a | 0 | n/a | n/a | n/a | n/a | n/a |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark_dir", type=Path)
    parser.add_argument("--year", type=int, default=datetime.now().year)
    parser.add_argument("--global-batch", type=int, default=128)
    args = parser.parse_args()
    print(
        summarize(
            args.benchmark_dir / "train.log",
            args.benchmark_dir / "gpu.csv",
            year=args.year,
            global_batch=args.global_batch,
        )
    )


if __name__ == "__main__":
    main()
