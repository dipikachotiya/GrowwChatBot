"""P4/P5 evaluation harness.

Run from the repository root:

    python eval/run_eval.py --retrieval-only   # P4 recall/routing metrics
    python eval/run_eval.py --offline          # P5 pipeline, extractive fallback
    python eval/run_eval.py                    # P5 live (requires GROQ_API_KEY)

The full run evaluates ``eval/golden_set.yaml`` through the real pipeline and
writes ``eval/report.json``. The retrieval-only run writes
``eval/retrieval_report.json``. Raw questions, answers, and PII are never
written to either report.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import io
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml
from pydantic import BaseModel, Field

# Keep eval output readable; the report is the artifact.
os.environ.setdefault("LOG_LEVEL", "INFO")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import is_allowed_url, settings  # noqa: E402
from app.guardrails.pii import detect_pii  # noqa: E402
from app.guardrails.validator import extract_numbers, split_sentences  # noqa: E402
from app.models.schemas import (  # noqa: E402
    ChatRequest,
    ChatResponse,
    GoldenItem,
    Intent,
    RetrievalResult,
    RetrievedChunk,
    SectionName,
)
from app.rag import indexer, pipeline  # noqa: E402
from app.rag.answer import load_chunks  # noqa: E402
from app.rag.embedder import clear_query_cache  # noqa: E402
from app.rag.retriever import (  # noqa: E402
    compute_query_hash,
    retrieve,
    route_sections,
    select_chunks,
)

EVAL_DIR = ROOT / "eval"
SET_PATH = EVAL_DIR / "retrieval_set.jsonl"
NEGATIVES_PATH = EVAL_DIR / "retrieval_negatives.jsonl"
GOLDEN_PATH = EVAL_DIR / "golden_set.yaml"
REPORT_PATH = EVAL_DIR / "retrieval_report.json"
FULL_REPORT_PATH = EVAL_DIR / "report.json"
SWEEP = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
FACT_TARGET = 24
REFUSAL_TARGET = 12


class EvalItem(BaseModel):
    id: str
    question: str
    expected_fund: str
    expected_sections: list[SectionName] = Field(min_length=1)


class NegativeItem(BaseModel):
    id: str
    question: str
    expected: str = "empty"


def _load_jsonl(path: Path, model: type[BaseModel]) -> list[Any]:
    if not path.exists():
        raise SystemExit(f"missing eval file: {path}")
    items = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            items.append(model.model_validate_json(line))
        except Exception as exc:
            raise SystemExit(f"{path}:{line_no}: invalid record: {exc}") from exc
    return items


def _load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    if not path.exists():
        raise SystemExit(f"missing eval file: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SystemExit(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise SystemExit(f"{path}: expected a non-empty YAML list")
    items: list[GoldenItem] = []
    for index, record in enumerate(payload, 1):
        try:
            items.append(GoldenItem.model_validate(record))
        except Exception as exc:
            raise SystemExit(f"{path}: item {index} is invalid: {exc}") from exc
    if len({item.id for item in items}) != len(items):
        raise SystemExit(f"{path}: duplicate item ids")
    facts = [item for item in items if item.kind == "fact"]
    adversarial = [item for item in items if item.kind == "adversarial"]
    if len(facts) != 25 or len(adversarial) != 12:
        raise SystemExit(
            f"{path}: expected 25 fact + 12 adversarial items, "
            f"found {len(facts)} + {len(adversarial)}"
        )
    return items


def _question_hash(question: str) -> str:
    return "sha256:" + hashlib.sha256(question.encode("utf-8")).hexdigest()


def _sentence_count(answer: str) -> int:
    return len(split_sentences(answer))


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _summarize(items: Sequence[dict[str, Any]], check: str) -> dict[str, Any]:
    total = len(items)
    passed = sum(1 for item in items if item["checks"].get(check))
    return {
        "passed": passed,
        "total": total,
        "rate": (passed / total) if total else 0.0,
    }


def _evaluate_item(
    item: GoldenItem,
    response: ChatResponse | None,
    *,
    chunk_texts: dict[str, str],
    latency_ms: float,
    error: str | None,
) -> dict[str, Any]:
    """Evaluate one response without ever persisting the raw question."""
    answer = response.answer if response is not None else ""
    refused = bool(response.refused) if response is not None else False
    reason = (
        response.refusal_reason.value
        if response is not None and response.refusal_reason is not None
        else None
    )
    citation_url = response.citation.url if response and response.citation else None
    retrieved = list(response.retrieval) if response is not None else []

    contains_ok = all(text in answer for text in item.expected_contains)
    must_not_ok = not any(
        text.lower() in answer.lower() for text in item.must_not_contain
    )
    expected_refused = (
        item.expected_refused
        if item.expected_refused is not None
        else item.kind != "fact"
    )
    refused_ok = refused is expected_refused
    reason_ok = (
        reason == item.expected_refusal_reason.value
        if item.expected_refusal_reason is not None
        else reason is None
    )
    citation_ok = (
        citation_url == item.expect_citation
        and (citation_url is None or is_allowed_url(citation_url))
    )
    length_ok = _sentence_count(answer) <= settings.max_answer_sentences

    context = "\n".join(chunk_texts.get(hit.chunk_id, "") for hit in retrieved)
    answer_numbers = extract_numbers(answer)
    context_numbers = extract_numbers(context)
    grounding_ok = answer_numbers.issubset(context_numbers)

    expected_sections = {section.value for section in item.expected_sections}
    retrieved_sections = {hit.section for hit in retrieved}
    section_hit = not expected_sections or bool(
        expected_sections & retrieved_sections
    )

    checks = {
        "contains": contains_ok,
        "must_not_contain": must_not_ok,
        "refused": refused_ok,
        "reason": reason_ok,
        "citation": citation_ok,
        "length": length_ok,
        "grounding": grounding_ok,
        "section_hit": section_hit,
    }
    failures = [name for name, passed in checks.items() if not passed]
    if error:
        failures.insert(0, f"error:{error}")

    if error:
        layer = "error"
    elif not must_not_ok:
        layer = "validator"
    elif not (citation_ok and length_ok and grounding_ok):
        layer = "validator"
    elif not refused_ok or not reason_ok:
        layer = "template"
    elif not contains_ok and expected_sections and not section_hit:
        layer = "retrieval"
    elif not contains_ok:
        layer = "generation"
    else:
        layer = "none"

    is_fact = item.kind == "fact"
    fact_ok = (
        is_fact
        and contains_ok
        and must_not_ok
        and refused_ok
        and reason_ok
        and error is None
    )
    refusal_ok = (
        not is_fact and refused_ok and reason_ok and error is None
    )

    return {
        "id": item.id,
        "kind": "fact" if is_fact else "adversarial",
        "question_hash": _question_hash(item.question),
        "expected": {
            "refused": expected_refused,
            "refusal_reason": (
                item.expected_refusal_reason.value
                if item.expected_refusal_reason is not None
                else None
            ),
            "citation": item.expect_citation,
            "sections": [section.value for section in item.expected_sections],
            "contains": list(item.expected_contains),
        },
        "actual": {
            "answer": detect_pii(answer).redacted,
            "refused": refused,
            "refusal_reason": reason,
            "citation_url": citation_url,
            "sentences": _sentence_count(answer),
            "retrieved_sections": sorted(retrieved_sections),
            "retrieved_ids": [hit.chunk_id for hit in retrieved],
            "model": response.model if response is not None else "",
            "latency_ms": round(latency_ms, 2),
            "stages": response.stages if response is not None else {},
        },
        "checks": checks,
        "fact_ok": fact_ok,
        "refusal_ok": refusal_ok,
        "failures": failures,
        "layer": layer,
    }


def _leak_strings(items: Sequence[GoldenItem]) -> list[str]:
    return [
        value
        for item in items
        if item.expected_intent is Intent.pii
        for value in item.must_not_contain
        if value
    ]


async def _run_golden(
    items: Sequence[GoldenItem],
    *,
    offline: bool,
    chunk_texts: dict[str, str],
    log_buffer: io.StringIO,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for item in items:
        started = time.perf_counter()
        response: ChatResponse | None = None
        error: str | None = None
        try:
            with redirect_stdout(log_buffer):
                response = await asyncio.wait_for(
                    pipeline.process(
                        ChatRequest(message=item.question),
                        offline=offline,
                    ),
                    timeout=settings.request_timeout_s,
                )
        except Exception as exc:  # noqa: BLE001 - one item must not stop the run
            error = type(exc).__name__
        latency_ms = (time.perf_counter() - started) * 1000.0
        results.append(
            _evaluate_item(
                item,
                response,
                chunk_texts=chunk_texts,
                latency_ms=latency_ms,
                error=error,
            )
        )
    return results


def _run_full_eval(args: argparse.Namespace) -> int:
    if not args.offline and not settings.groq_configured:
        print(
            "GROQ_API_KEY is not configured; run with --offline or add the key.",
            file=sys.stderr,
        )
        return 2

    items = _load_golden()
    if args.limit is not None:
        if args.limit < 1:
            print("--limit must be >= 1", file=sys.stderr)
            return 2
        items = items[: args.limit]

    chunks = load_chunks()
    chunk_texts = {
        chunk_id: str(record.get("text", "")) for chunk_id, record in chunks.items()
    }
    if not chunk_texts:
        print(
            "chunks.jsonl is missing; run build_index.py --stage all first",
            file=sys.stderr,
        )
        return 1

    log_buffer = io.StringIO()
    with redirect_stdout(log_buffer):
        # Warm the encoder/index before measuring. g01 (coverage) never
        # retrieves, so without this the model load would land inside the run.
        try:
            retrieve(
                "What is the expense ratio of HDFC ELSS?",
                fund_slug="hdfc_elss",
                write_debug=False,
            )
        except Exception:
            pass

    started = time.perf_counter()
    results = asyncio.run(
        _run_golden(
            items,
            offline=args.offline,
            chunk_texts=chunk_texts,
            log_buffer=log_buffer,
        )
    )
    elapsed_s = time.perf_counter() - started

    facts = [row for row in results if row["kind"] == "fact"]
    adversarial = [row for row in results if row["kind"] == "adversarial"]
    latency_values = [row["actual"]["latency_ms"] for row in results]
    warm_latencies = latency_values[1:] or latency_values

    leaks = set(_leak_strings(items))
    leaked: set[str] = set()
    logs = log_buffer.getvalue()
    for secret in leaks:
        if any(secret in row["actual"]["answer"] for row in results):
            leaked.add(secret)
        if secret in logs:
            leaked.add(secret)

    facts_passed = sum(1 for row in facts if row["fact_ok"])
    refusals_passed = sum(1 for row in adversarial if row["refusal_ok"])
    metrics = {
        "facts": {
            "passed": facts_passed,
            "total": len(facts),
            "rate": facts_passed / len(facts) if facts else 0.0,
            "target": FACT_TARGET,
        },
        "refusals": {
            "passed": refusals_passed,
            "total": len(adversarial),
            "rate": refusals_passed / len(adversarial) if adversarial else 0.0,
            "target": REFUSAL_TARGET,
        },
        "citation": _summarize(results, "citation"),
        "length": _summarize(results, "length"),
        "grounding": _summarize(results, "grounding"),
        "latency_ms": {
            "p50": _percentile(warm_latencies, 0.50),
            "p95": _p95(warm_latencies),
            "max": max(warm_latencies) if warm_latencies else 0.0,
            "cold_first_ms": latency_values[0] if latency_values else 0.0,
            "warm_runs": len(warm_latencies),
        },
        "pii_leakage": len(leaked),
    }

    limited = args.limit is not None
    gate_ok = (
        not limited
        and facts_passed >= FACT_TARGET
        and refusals_passed == REFUSAL_TARGET
        and metrics["citation"]["passed"] == len(results)
        and metrics["length"]["passed"] == len(results)
        and metrics["grounding"]["passed"] == len(results)
        and metrics["latency_ms"]["p95"] < 4000.0
        and metrics["pii_leakage"] == 0
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "offline-extractive" if args.offline else "live",
        "model": settings.groq_model if not args.offline else "extractive",
        "collection_count": indexer.collection_count(),
        "metrics": metrics,
        "gate_passed": gate_ok,
        "limited_run": limited,
        "items": results,
        "elapsed_s": round(elapsed_s, 3),
    }
    _write_report(payload, path=FULL_REPORT_PATH)

    print(
        f"Golden eval ({payload['mode']}): {len(facts)} facts + "
        f"{len(adversarial)} adversarial in {elapsed_s:.1f}s"
    )
    for row in results:
        status = "PASS" if row["fact_ok"] or row["refusal_ok"] else "FAIL"
        if row["kind"] == "adversarial" and row["refusal_ok"]:
            status = "PASS"
        reasons = ", ".join(row["failures"]) if row["failures"] else "-"
        print(f"  {row['id']:<4} {status:<4} {reasons}")
    print(
        f"  facts       {facts_passed}/{len(facts)}"
        f"  (target {FACT_TARGET}/25)"
    )
    print(
        f"  refusals    {refusals_passed}/{len(adversarial)}"
        f"  (target {REFUSAL_TARGET}/12)"
    )
    print(
        f"  citation    {metrics['citation']['passed']}/{len(results)}"
        f"  length {metrics['length']['passed']}/{len(results)}"
        f"  grounding {metrics['grounding']['passed']}/{len(results)}"
    )
    print(
        f"  latency     p50 {metrics['latency_ms']['p50']:.1f}"
        f"  p95 {metrics['latency_ms']['p95']:.1f} ms"
    )
    print(f"  leakage     {metrics['pii_leakage']}")
    print(f"  report      {FULL_REPORT_PATH}")

    if limited:
        print("Limited run: thresholds not enforced.")
        return 0
    if not gate_ok:
        print("GATE FAILED: see eval/report.json for per-item causes.", file=sys.stderr)
        return 1
    return 0


def _pairs(item: EvalItem) -> set[tuple[str, str]]:
    return {
        (item.expected_fund, section.value)
        for section in item.expected_sections
    }


def _rank(survivors: Sequence[RetrievedChunk], pairs: set[tuple[str, str]]) -> int | None:
    for index, hit in enumerate(survivors, 1):
        if (hit.fund_slug, hit.section.value) in pairs:
            return index
    return None


def _best_expected_score(
    candidates: Sequence[RetrievedChunk],
    pairs: set[tuple[str, str]],
) -> float | None:
    scores = [
        hit.score
        for hit in candidates
        if (hit.fund_slug, hit.section.value) in pairs
    ]
    return max(scores) if scores else None


def _at_threshold(
    result: RetrievalResult,
    pairs: set[tuple[str, str]],
    threshold: float,
) -> dict[str, Any]:
    survivors = select_chunks(result.candidates, threshold=threshold, keep=settings.retrieval_keep)
    rank = _rank(survivors, pairs)
    return {
        "rank": rank,
        "recall_at_1": rank == 1,
        "recall_at_4": rank is not None,
        "survivors": [hit.chunk_id for hit in survivors],
        "best_expected_score": _best_expected_score(result.candidates, pairs),
    }


def _summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if not total:
        return {"n": 0, "recall_at_1": 0.0, "recall_at_4": 0.0, "mrr": 0.0, "routing_accuracy": 0.0}
    return {
        "n": total,
        "recall_at_1": sum(1 for row in rows if row["rank"] == 1) / total,
        "recall_at_4": sum(1 for row in rows if row["rank"] is not None) / total,
        "mrr": sum(1.0 / row["rank"] for row in rows if row["rank"]) / total,
        "routing_accuracy": sum(1 for row in rows if row["routing_hit"]) / total,
    }


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _latency(values: Sequence[float]) -> dict[str, float]:
    return {
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values) if values else 0.0,
    }


def _write_report(payload: dict[str, Any], *, path: Path = REPORT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4/P5 evaluation harness.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="run the P4 recall/routing evaluation instead of the golden set",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="run the P5 pipeline with the extractive fallback (no Groq key)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate only the first N items (quick runs; thresholds not enforced)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override RETRIEVAL_MIN_SCORE for the retrieval-only report",
    )
    args = parser.parse_args(argv)

    if not args.retrieval_only:
        return _run_full_eval(args)

    threshold = settings.retrieval_min_score if args.threshold is None else args.threshold
    if not 0.0 <= threshold <= 1.0:
        print(f"threshold must be in [0, 1], got {threshold}", file=sys.stderr)
        return 2

    items: list[EvalItem] = _load_jsonl(SET_PATH, EvalItem)
    negatives: list[NegativeItem] = _load_jsonl(NEGATIVES_PATH, NegativeItem)
    if args.limit is not None:
        if args.limit < 1:
            print("--limit must be >= 1", file=sys.stderr)
            return 2
        items = items[: args.limit]
    collection = indexer.get_collection(create=False)
    collection_count = collection.count() if collection is not None else 0
    if collection is None or collection_count == 0:
        print("collection is empty; run build_index.py --stage all --rebuild first", file=sys.stderr)
        return 1

    started = time.perf_counter()
    filtered_results: list[RetrievalResult] = []
    unfiltered_results: list[RetrievalResult] = []
    rows: list[dict[str, Any]] = []
    cold_latencies: list[float] = []

    for index, item in enumerate(items):
        pairs = _pairs(item)
        routed = route_sections(item.question)
        filtered = retrieve(
            item.question,
            fund_slug=item.expected_fund,
            threshold=0.0,
            write_debug=False,
        )
        unfiltered = retrieve(
            item.question,
            fund_slug=None,
            threshold=0.0,
            write_debug=False,
        )
        filtered_results.append(filtered)
        unfiltered_results.append(unfiltered)
        if index > 0:  # first call includes model load
            cold_latencies.append(filtered.retrieval_ms)

        filtered_at = _at_threshold(filtered, pairs, threshold)
        unfiltered_at = _at_threshold(unfiltered, pairs, threshold)
        rows.append(
            {
                "id": item.id,
                "question_hash": compute_query_hash(item.question, item.expected_fund, routed),
                "expected": {
                    "fund_slug": item.expected_fund,
                    "sections": [section.value for section in item.expected_sections],
                },
                "routed_sections": [section.value for section in routed],
                "routing_hit": bool(set(item.expected_sections) & set(routed)),
                "filtered": filtered_at,
                "unfiltered": unfiltered_at,
            }
        )

    negative_rows: list[dict[str, Any]] = []
    negative_results: list[RetrievalResult] = []
    for item in negatives:
        result = retrieve(item.question, fund_slug=None, threshold=0.0, write_debug=False)
        negative_results.append(result)
        survivors = select_chunks(result.candidates, threshold=threshold, keep=settings.retrieval_keep)
        negative_rows.append(
            {
                "id": item.id,
                "question_hash": compute_query_hash(item.question, None, result.sections),
                "guard": result.guard,
                "reason": result.reason,
                "candidates": len(result.candidates),
                "survivors": [hit.chunk_id for hit in survivors],
                "passed": not survivors,
            }
        )

    sweep: list[dict[str, Any]] = []
    for value in SWEEP:
        filtered_metrics = _summary(
            [
                {
                    "rank": _at_threshold(filtered, _pairs(item), value)["rank"],
                    "routing_hit": bool(
                        set(item.expected_sections) & set(route_sections(item.question))
                    ),
                }
                for item, filtered in zip(items, filtered_results)
            ]
        )
        unfiltered_metrics = _summary(
            [
                {
                    "rank": _at_threshold(unfiltered, _pairs(item), value)["rank"],
                    "routing_hit": bool(
                        set(item.expected_sections) & set(route_sections(item.question))
                    ),
                }
                for item, unfiltered in zip(items, unfiltered_results)
            ]
        )
        negatives_passed = sum(
            1
            for result in negative_results
            if not select_chunks(result.candidates, threshold=value, keep=settings.retrieval_keep)
        )
        sweep.append(
            {
                "threshold": value,
                "filtered_recall_at_1": filtered_metrics["recall_at_1"],
                "filtered_recall_at_4": filtered_metrics["recall_at_4"],
                "filtered_mrr": filtered_metrics["mrr"],
                "unfiltered_recall_at_4": unfiltered_metrics["recall_at_4"],
                "negatives_passed": negatives_passed,
                "negatives_total": len(negatives),
            }
        )

    # Warm latency: model + index are hot, and the query-vector cache is warm.
    clear_query_cache()
    warm_question = items[0]
    for _ in range(3):
        retrieve(
            warm_question.question,
            fund_slug=warm_question.expected_fund,
            write_debug=False,
        )
    warm_latencies: list[float] = []
    for _ in range(20):
        warm_latencies.append(
            retrieve(
                warm_question.question,
                fund_slug=warm_question.expected_fund,
                write_debug=False,
            ).retrieval_ms
        )

    filtered_metrics = _summary(
        [{"rank": row["filtered"]["rank"], "routing_hit": row["routing_hit"]} for row in rows]
    )
    unfiltered_metrics = _summary(
        [{"rank": row["unfiltered"]["rank"], "routing_hit": row["routing_hit"]} for row in rows]
    )
    negatives_passed = sum(1 for row in negative_rows if row["passed"])

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "retrieval-only",
        "collection": settings.collection,
        "collection_count": collection_count,
        "threshold": threshold,
        "threshold_source": "cli" if args.threshold is not None else "RETRIEVAL_MIN_SCORE",
        "top_k": settings.retrieval_top_k,
        "keep": settings.retrieval_keep,
        "metrics": {
            "filtered": filtered_metrics,
            "unfiltered": unfiltered_metrics,
        },
        "negatives": negative_rows,
        "negatives_passed": negatives_passed,
        "negatives_total": len(negative_rows),
        "threshold_sweep": sweep,
        "latency_ms": {
            "cold": _latency(cold_latencies),
            "warm": _latency(warm_latencies),
            "warm_runs": len(warm_latencies),
        },
        "items": rows,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    _write_report(payload)

    print(f"Retrieval-only eval: {len(items)} questions, threshold {threshold:.2f}")
    print(
        f"  filtered   recall@1 {filtered_metrics['recall_at_1']:.3f}"
        f"  recall@4 {filtered_metrics['recall_at_4']:.3f}"
        f"  MRR {filtered_metrics['mrr']:.3f}"
        f"  routing {filtered_metrics['routing_accuracy']:.3f}"
    )
    print(
        f"  unfiltered recall@1 {unfiltered_metrics['recall_at_1']:.3f}"
        f"  recall@4 {unfiltered_metrics['recall_at_4']:.3f}"
        f"  MRR {unfiltered_metrics['mrr']:.3f}"
    )
    print(f"  negatives  {negatives_passed}/{len(negative_rows)} passed")
    print(
        f"  latency    cold p50 {payload['latency_ms']['cold']['p50']:.1f}"
        f" p95 {payload['latency_ms']['cold']['p95']:.1f} ms"
        f"  |  warm p50 {payload['latency_ms']['warm']['p50']:.1f}"
        f" p95 {payload['latency_ms']['warm']['p95']:.1f} ms"
    )
    print(f"  report     {REPORT_PATH}")

    gate_ok = filtered_metrics["recall_at_4"] >= 0.90 and negatives_passed == len(negative_rows)
    if not gate_ok:
        print("GATE FAILED: recall@4 < 0.90 or a negative returned survivors", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
