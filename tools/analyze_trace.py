from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class CategorySummary:
    category: str
    event_count: int
    total_ms: float


@dataclass(frozen=True)
class EventSummary:
    name: str
    trace_category: str
    category: str
    event_count: int
    total_ms: float
    avg_ms: float


@dataclass(frozen=True)
class TraceSummary:
    event_count: int
    total_duration_ms: float
    categories: list[CategorySummary]


def categorize_event(name: str, trace_category: str = "") -> str:
    text = f"{trace_category} {name}".lower()

    if "nccl" in text or "all_reduce" in text or "allreduce" in text:
        return "nccl"
    if "dataloader" in text:
        return "dataloader"
    if "optimizer" in text or "adam" in text:
        return "optimizer"
    if "distributeddataparallel" in text:
        return "ddp"
    if "synchronize" in text or "cudaeventrecord" in text or "cudaeventquery" in text:
        return "sync"
    if (
        "attention" in text
        or "scaled_dot_product" in text
        or "flash" in text
        or "fmha" in text
        or "sdpa" in text
    ):
        return "attention"
    if (
        "matmul" in text
        or "gemm" in text
        or "cutlass" in text
        or "aten::mm" in text
        or "aten::bmm" in text
        or "aten::addmm" in text
    ):
        return "matmul"
    if (
        "cudamalloc" in text
        or "cudafree" in text
        or "cuda memory" in text
        or "aten::empty" in text
        or "aten::zeros_like" in text
    ):
        return "memory"
    if "kernel" in trace_category.lower():
        return "cuda_kernel"
    if "cpu" in trace_category.lower() or name.startswith("aten::"):
        return "cpu_op"
    return "other"


def duration_ms(event: dict[str, Any]) -> float | None:
    duration = event.get("dur")
    if not isinstance(duration, (int, float)):
        return None
    if duration <= 0:
        return None
    return float(duration) / 1000.0


def duration_events(events: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    for event in events:
        if duration_ms(event) is not None:
            yield event


def summarize_events(events: Iterable[dict[str, Any]]) -> TraceSummary:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    event_count = 0
    total_duration_ms = 0.0

    for event in duration_events(events):
        ms = duration_ms(event)
        if ms is None:
            continue
        category = categorize_event(str(event.get("name", "")), str(event.get("cat", "")))
        totals[category] += ms
        counts[category] += 1
        event_count += 1
        total_duration_ms += ms

    categories = [
        CategorySummary(category, counts[category], totals[category])
        for category in totals
    ]
    categories.sort(key=lambda item: item.total_ms, reverse=True)
    return TraceSummary(event_count, total_duration_ms, categories)


def top_events(
    events: Iterable[dict[str, Any]],
    *,
    limit: int = 20,
    category: str | None = None,
) -> list[EventSummary]:
    totals: dict[tuple[str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    trace_categories: dict[tuple[str, str], set[str]] = defaultdict(set)

    for event in duration_events(events):
        name = str(event.get("name", ""))
        trace_category = str(event.get("cat", ""))
        assigned_category = categorize_event(name, trace_category)
        if category is not None and assigned_category != category:
            continue
        ms = duration_ms(event)
        if ms is None:
            continue
        key = (name, assigned_category)
        totals[key] += ms
        counts[key] += 1
        trace_categories[key].add(trace_category)

    summaries = [
        EventSummary(
            name=name,
            trace_category=single_or_mixed(trace_categories[key]),
            category=assigned_category,
            event_count=counts[key],
            total_ms=total_ms,
            avg_ms=total_ms / counts[key],
        )
        for key, total_ms in totals.items()
        for name, assigned_category in [key]
    ]
    summaries.sort(key=lambda item: item.total_ms, reverse=True)
    return summaries[:limit]


def load_trace(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        trace = json.load(file)
    events = trace.get("traceEvents")
    if not isinstance(events, list):
        raise ValueError(f"Trace file does not contain a traceEvents list: {path}")
    return events


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    header = "  ".join(headers[index].ljust(widths[index]) for index in range(len(headers)))
    rule = "  ".join("-" * widths[index] for index in range(len(headers)))
    body = [
        "  ".join(row[index].ljust(widths[index]) for index in range(len(headers)))
        for row in rows
    ]
    return "\n".join([header, rule, *body])


def render_summary(
    trace_path: Path,
    summary: TraceSummary,
    events: list[EventSummary],
) -> str:
    category_rows = [
        [
            item.category,
            str(item.event_count),
            f"{item.total_ms:.3f}",
            f"{percentage(item.total_ms, summary.total_duration_ms):.1f}%",
        ]
        for item in summary.categories
    ]
    event_rows = [
        [
            item.category,
            str(item.event_count),
            f"{item.total_ms:.3f}",
            f"{item.avg_ms:.3f}",
            shorten(item.name, 92),
        ]
        for item in events
    ]

    lines = [
        f"Trace: {trace_path}",
        f"Duration events: {summary.event_count}",
        f"Summed duration: {summary.total_duration_ms:.3f} ms",
        "",
        "By category:",
        format_table(["category", "events", "total_ms", "share"], category_rows),
        "",
        "Top events:",
        format_table(["category", "events", "total_ms", "avg_ms", "name"], event_rows),
    ]
    return "\n".join(lines)


def percentage(value: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return value / total * 100.0


def shorten(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def single_or_mixed(values: set[str]) -> str:
    if len(values) == 1:
        return next(iter(values))
    return "mixed"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a PyTorch profiler Chrome trace.")
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--category", choices=[
        "attention",
        "cpu_op",
        "cuda_kernel",
        "dataloader",
        "ddp",
        "matmul",
        "memory",
        "nccl",
        "optimizer",
        "other",
        "sync",
    ])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    events = load_trace(args.trace_path)
    summary = summarize_events(events)
    heavy_events = top_events(events, limit=args.top, category=args.category)
    print(render_summary(args.trace_path, summary, heavy_events))


if __name__ == "__main__":
    main()
