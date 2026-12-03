from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil, floor
from random import Random

from .attribution import _group, _metrics
from .report import comparison


def _resample(groups, draws):
    # Give every draw its own ID so grouping still counts repeated requests.
    return [
        {**row, "request_id": str(draw_id)}
        for draw_id, request_id in enumerate(draws)
        for row in groups[request_id]
    ]


def _collect(values, metrics):
    for name, value in metrics.items():
        if isinstance(value, dict):
            _collect(values.setdefault(name, {}), value)
        else:
            values.setdefault(name, []).append(value)


def _fill_source_counts(values, rows, resamples):
    sources = values["sources"]
    for name in sorted({str(row.get("source", "unknown")) for row in rows}):
        # Percentiles sort the samples, so missing draws can be filled in together.
        counts = sources.setdefault(name, {"rows": [], "stages": {}})["rows"]
        counts.extend([0] * (resamples - len(counts)))


def _percentile(values, fraction):
    index = (len(values) - 1) * fraction
    lower, upper = values[floor(index)], values[ceil(index)]
    return lower + (upper - lower) * (index - floor(index))


def _intervals(values):
    intervals = {}
    for name, samples in values.items():
        if isinstance(samples, dict):
            intervals[name] = _intervals(samples)
        else:
            samples.sort()
            intervals[name] = {"lower": _percentile(samples, 0.025), "upper": _percentile(samples, 0.975)}
    return intervals


def bootstrap_intervals(
    rows: Sequence[Mapping[str, object]],
    teacher_k: int,
    resamples: int,
    seed: int,
    repaired_rows: Sequence[Mapping[str, object]] | None = None,
) -> tuple[dict[str, object], dict[str, object] | None, dict[str, object] | None]:
    """Return absolute intervals and, with paired input, repaired and comparison intervals."""
    if resamples < 1:
        raise ValueError("bootstrap resamples must be positive")
    baseline_groups = _group(rows)
    repaired_groups = _group(repaired_rows) if repaired_rows is not None else None
    if repaired_groups is not None and baseline_groups.keys() != repaired_groups.keys():
        raise ValueError("paired bootstrap requires matching request IDs")

    rng = Random(seed)
    request_ids = list(baseline_groups)
    baseline_values, repaired_values, comparison_values = {}, {}, {}
    if request_ids:
        for _ in range(resamples):
            draws = rng.choices(request_ids, k=len(request_ids))
            baseline = _metrics(_resample(baseline_groups, draws), teacher_k)
            _collect(baseline_values, baseline)
            if repaired_groups is not None:
                repaired = _metrics(_resample(repaired_groups, draws), teacher_k)
                _collect(repaired_values, repaired)
                _collect(comparison_values, comparison(baseline, repaired)["metrics"])

        _fill_source_counts(baseline_values, rows, resamples)
        if repaired_rows is not None:
            _fill_source_counts(repaired_values, repaired_rows, resamples)

    metadata = {
        "method": "request-level percentile bootstrap",
        "confidence_level": 0.95,
        "resamples": resamples,
        "seed": seed,
        "warning": "Descriptive intervals quantify sampling uncertainty and do not establish causal validity.",
    }
    baseline_result = {**metadata, "intervals": _intervals(baseline_values)}
    if repaired_groups is None:
        return baseline_result, None, None
    return (
        baseline_result,
        {**metadata, "intervals": _intervals(repaired_values)},
        {**metadata, "paired": True, "intervals": _intervals(comparison_values)},
    )
