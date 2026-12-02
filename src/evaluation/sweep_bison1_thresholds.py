#!/usr/bin/env python3
"""Sweep clean-confidence thresholds on a saved Bison1 evaluation report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "evaluation"))

from evaluate_bison1_decision_model import (  # noqa: E402
    DEFAULT_REPORT_DIR,
    compute_metrics,
)

DEFAULT_THRESHOLDS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
VARIANT_ORDER = ("original_error", "edited_clean", "unedited_clean", "unedited_error")


def find_latest_report(report_dir: Path = DEFAULT_REPORT_DIR) -> Path:
    """Return the most recent *_eval_*.json evaluation report in report_dir."""
    candidates = [
        p
        for p in report_dir.glob("*_eval_*.json")
        if p.is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No *_eval_*.json reports found in {report_dir}")
    # Sort by the trailing UTC timestamp segment (e.g. 20261129T193704Z) so jev/bison1 sort together.
    candidates.sort(key=lambda p: (p.stem.rsplit("_eval_", 1)[-1], p.name))
    return candidates[-1]


def parse_thresholds(raw_values: Sequence[str]) -> list[float]:
    """Parse space- or comma-separated clean-confidence thresholds in [0.0, 1.0]."""
    parsed: list[float] = []
    seen: set[float] = set()
    for item in raw_values:
        for part in item.split(","):
            token = part.strip()
            if not token:
                continue
            value = round(float(token), 6)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Threshold must be between 0.0 and 1.0, got {value}")
            if value not in seen:
                seen.add(value)
                parsed.append(value)
    if not parsed:
        raise ValueError("At least one threshold is required")
    return sorted(parsed)


def parse_reviewers(raw_values: Sequence[str] | None) -> list[str]:
    """Normalize optional reviewer filter arguments."""
    if not raw_values:
        return []
    reviewers: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        for part in item.split(","):
            name = part.strip().lower()
            if name and name not in seen:
                seen.add(name)
                reviewers.append(name)
    return reviewers


def evaluate_threshold(
    results: Sequence[Mapping[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Re-score saved probabilities using (1.0 - probability) < threshold."""
    scored: list[SimpleNamespace] = []
    variant_buckets: dict[str, list[SimpleNamespace]] = {}

    for row in results:
        probability = float(row["probability"])
        expected = bool(row["expected_violation"])
        predicted = (1.0 - probability) < threshold
        item = SimpleNamespace(
            expected_violation=expected,
            predicted_violation=predicted,
            latency_seconds=float(row.get("latency_seconds", 0.0)),
        )
        scored.append(item)
        variant = str(row.get("variant", "unknown"))
        variant_buckets.setdefault(variant, []).append(item)

    metrics = compute_metrics(scored)
    by_variant = {
        variant: compute_metrics(variant_buckets[variant])
        for variant in VARIANT_ORDER
        if variant in variant_buckets
    }
    return {
        "clean_confidence_threshold": threshold,
        "violation_probability_cutoff": round(1.0 - threshold, 6),
        **metrics,
        "by_variant": by_variant,
    }


def sweep_report(
    report: Mapping[str, Any],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    reviewers: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Evaluate a list of thresholds on a loaded evaluation report."""
    raw_results = report.get("results")
    if not isinstance(raw_results, list) or not raw_results:
        raise ValueError("Report contains no 'results' entries to evaluate")

    if reviewers:
        allowed = set(reviewers)
        filtered = [r for r in raw_results if str(r.get("reviewer", "")).lower() in allowed]
        if not filtered:
            raise ValueError(f"No results matched reviewers: {', '.join(reviewers)}")
    else:
        filtered = raw_results

    return [evaluate_threshold(filtered, t) for t in thresholds]


def format_table(
    rows: Sequence[Mapping[str, Any]],
    baseline_threshold: float | None = None,
) -> str:
    """Format threshold sweep metrics as an aligned text table."""
    present_variants = [
        v for v in VARIANT_ORDER if any(v in row["by_variant"] for row in rows)
    ]
    variant_labels = {
        "original_error": "Orig",
        "edited_clean": "Edit",
        "unedited_clean": "UnedClean",
        "unedited_error": "UnedErr",
    }
    variant_header = "  ".join(f"{variant_labels[v]:>9}" for v in present_variants)
    header = (
        f"{'Thresh':>6}  {'p Cut':>6}  {'Accuracy':>16}  "
        f"{'TP':>3} {'FN':>3} {'FP':>3} {'TN':>3}  "
        f"{'Recall':>7}  {'Spec':>7}  {'Prec':>7}  {'F1':>7}"
    )
    if variant_header:
        header = f"{header}  {variant_header}"
    lines = [header, "-" * len(header)]

    for row in rows:
        t = float(row["clean_confidence_threshold"])
        p_cut = float(row["violation_probability_cutoff"])
        acc_str = f"{row['correct']}/{row['total_cases']} ({row['accuracy']:.2%})"
        var_cells = []
        for v in present_variants:
            vm = row["by_variant"].get(v)
            cell = f"{vm['correct']}/{vm['total_cases']}" if vm else "-"
            var_cells.append(f"{cell:>9}")
        line = (
            f"{t:>6.2f}  {p_cut:>6.2f}  {acc_str:>16}  "
            f"{row['tp_error_caught']:>3} {row['fn_error_missed']:>3} "
            f"{row['fp_clean_flagged']:>3} {row['tn_clean_passed']:>3}  "
            f"{row['recall_original_errors']:>7.2%}  "
            f"{row['specificity_edited_clean']:>7.2%}  "
            f"{row['precision']:>7.2%}  "
            f"{row['f1']:>7.2%}"
        )
        if var_cells:
            line = f"{line}  {'  '.join(var_cells)}"
        if baseline_threshold is not None and abs(t - baseline_threshold) < 1e-9:
            line = f"{line}  *baseline"
        lines.append(line)

    best_acc = max(rows, key=lambda r: (r["accuracy"], r["f1"]))
    best_f1 = max(rows, key=lambda r: (r["f1"], r["accuracy"]))
    lines.append("")
    lines.append(
        f"Best Accuracy: thresh={best_acc['clean_confidence_threshold']:.2f} "
        f"(p>{best_acc['violation_probability_cutoff']:.2f}) -> "
        f"{best_acc['correct']}/{best_acc['total_cases']} ({best_acc['accuracy']:.2%}), "
        f"F1={best_acc['f1']:.2%}"
    )
    lines.append(
        f"Best F1:       thresh={best_f1['clean_confidence_threshold']:.2f} "
        f"(p>{best_f1['violation_probability_cutoff']:.2f}) -> "
        f"F1={best_f1['f1']:.2%}, "
        f"Acc={best_f1['correct']}/{best_f1['total_cases']} ({best_f1['accuracy']:.2%})"
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Path to a saved bison1_eval_*.json report (defaults to latest in reports/evaluation/).",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        default=[f"{t:.2f}" for t in DEFAULT_THRESHOLDS],
        help="Space- or comma-separated clean-confidence thresholds in [0.0, 1.0].",
    )
    parser.add_argument(
        "--reviewer",
        "--reviewers",
        dest="reviewers",
        nargs="+",
        default=None,
        help="Optional reviewer filter (space- or comma-separated).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save sweep results as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report_path = args.report or find_latest_report()
    if not report_path.is_file():
        print(f"Error: report file not found: {report_path}", file=sys.stderr)
        return 2

    thresholds = parse_thresholds(args.thresholds)
    reviewers = parse_reviewers(args.reviewers)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = sweep_report(report, thresholds=thresholds, reviewers=reviewers)

    config = report.get("config", {})
    baseline = config.get("clean_confidence_threshold")
    baseline_val = float(baseline) if isinstance(baseline, (int, float)) else None
    total_cases = rows[0]["total_cases"]
    scope = f"reviewers={','.join(reviewers)}" if reviewers else "all reviewers"
    print(f"Report: {report_path} ({total_cases} cases, {scope})")
    if baseline_val is not None:
        print(f"Saved baseline clean_confidence_threshold: {baseline_val:.2f}")
    print()
    print(format_table(rows, baseline_threshold=baseline_val))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_report": str(report_path),
            "reviewers_filter": reviewers,
            "baseline_threshold": baseline_val,
            "thresholds": rows,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved sweep JSON to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
