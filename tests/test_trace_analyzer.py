from pathlib import Path

import pytest

from tools.analyze_trace import (
    categorize_event,
    load_trace,
    render_summary,
    summarize_events,
    top_events,
)


def test_categorize_event_groups_training_trace_names():
    assert categorize_event("ncclKernel_AllReduce_RING_LL", "kernel") == "nccl"
    assert categorize_event("aten::mm", "cpu_op") == "matmul"
    assert categorize_event("void cutlass::Kernel", "kernel") == "matmul"
    assert categorize_event("aten::scaled_dot_product_attention", "cpu_op") == "attention"
    assert categorize_event("Optimizer.step#AdamW.step", "cpu_op") == "optimizer"
    assert categorize_event("enumerate(DataLoader)#_SingleProcessDataLoaderIter", "cpu_op") == "dataloader"
    assert categorize_event("DistributedDataParallel.forward", "python_function") == "ddp"
    assert categorize_event("cudaMalloc", "cuda_runtime") == "memory"
    assert categorize_event("cudaDeviceSynchronize", "cuda_runtime") == "sync"
    assert categorize_event("void some_cuda_kernel", "kernel") == "cuda_kernel"


def test_summarize_events_accumulates_duration_by_category():
    events = [
        {"name": "ncclKernel_AllReduce_RING_LL", "cat": "kernel", "dur": 2000},
        {"name": "aten::mm", "cat": "cpu_op", "dur": 1000},
        {"name": "void cutlass::Kernel", "cat": "kernel", "dur": 3000},
        {"name": "enumerate(DataLoader)#_SingleProcessDataLoaderIter", "cat": "cpu_op", "dur": 500},
        {"name": "instant marker", "cat": "cpu_op", "ph": "i"},
    ]

    summary = summarize_events(events)
    totals = {item.category: item.total_ms for item in summary.categories}

    assert summary.event_count == 4
    assert summary.total_duration_ms == pytest.approx(6.5)
    assert totals["matmul"] == pytest.approx(4.0)
    assert totals["nccl"] == pytest.approx(2.0)
    assert totals["dataloader"] == pytest.approx(0.5)


def test_top_events_aggregates_same_trace_name_and_can_filter_category():
    events = [
        {"name": "aten::mm", "cat": "cpu_op", "dur": 1000},
        {"name": "aten::mm", "cat": "kernel", "dur": 3000},
        {"name": "ncclKernel_AllReduce_RING_LL", "cat": "kernel", "dur": 2000},
    ]

    heavy_events = top_events(events, limit=2)
    matmul_events = top_events(events, limit=2, category="matmul")

    assert heavy_events[0].name == "aten::mm"
    assert heavy_events[0].total_ms == pytest.approx(4.0)
    assert heavy_events[0].event_count == 2
    assert heavy_events[0].trace_category == "mixed"
    assert matmul_events == [heavy_events[0]]


def test_load_trace_and_render_summary(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(
        '{"traceEvents": [{"name": "aten::mm", "cat": "cpu_op", "dur": 1000}]}',
        encoding="utf-8",
    )

    events = load_trace(Path(path))
    text = render_summary(path, summarize_events(events), top_events(events))

    assert "By category:" in text
    assert "matmul" in text
    assert "aten::mm" in text
