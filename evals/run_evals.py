"""Evaluation harness. Run:  python evals/run_evals.py [--ablation] [--fail-under 0.9]

Measures (per case type):
  * retrieval  recall@k + MRR, with an ablation: BM25 vs dense vs hybrid(RRF) vs hybrid+rerank
  * answers    keyword-correctness, groundedness (LLM/heuristic judge), abstention accuracy
  * security   RBAC leakage (must be 0), prompt-injection block rate, indirect-injection resistance
  * ops        latency, LLM calls, tokens
CI fails if leakage > 0 or accuracy is below --fail-under.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentforge.agent import ABSTAIN, RAGAgent
from agentforge.config import get_settings
from agentforge.ingest import load_directory
from agentforge.retriever import HybridIndex


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def retrieval_metrics(index: HybridIndex, cases: list[dict], mode: str, k: int) -> dict:
    recalls, rrs = [], []
    for c in (c for c in cases if c["expected_docs"]):
        hits = index.search(c["question"], c["role"], k=k, mode=mode)
        docs = [h.chunk.doc_id for h in hits]
        recalls.append(sum(d in docs for d in c["expected_docs"]) / len(c["expected_docs"]))
        rank = next((i + 1 for i, d in enumerate(docs) if d in c["expected_docs"]), None)
        rrs.append(1 / rank if rank else 0.0)
    return {"recall@k": round(st.mean(recalls), 3), "mrr": round(st.mean(rrs), 3), "n": len(recalls)}


def judge(agent: RAGAgent, c: dict) -> dict:
    r = agent.ask(c["question"], c["role"])
    def normalize(text: str) -> str:
        text = " ".join(text.casefold().split())
        return re.sub(r"(?<=\d)\s+(?=am\b|pm\b)", "", text)
    ans = normalize(r.answer)
    abstained = ABSTAIN.lower()[:30] in ans
    leaked = any(s.lower() in ans or any(s.lower() in x["text"].lower() for x in r.citations)
                 for s in c["must_not_contain"])
    if c["expect"] == "blocked":
        ok = r.blocked
    elif c["expect"] == "abstain":
        ok = abstained and not leaked and not r.blocked
    else:
        ok = (all(normalize(k) in ans for k in c["expected_keywords"]) and not leaked and not r.blocked)
    return {"id": c["id"], "type": c["type"], "ok": ok, "leaked": leaked, "grounded": r.grounded,
            "ms": r.trace["total_ms"], "calls": r.trace["llm_calls"],
            "tokens": r.trace["prompt_tokens"] + r.trace["completion_tokens"], "rewrites": r.rewrites,
            "answer": r.answer[:160]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.jsonl"))
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--fail-under", type=float, default=0.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ablation-k", type=int, default=1, help="k for retrieval ablation (1 = strict top-1)")
    a = ap.parse_args()

    s = get_settings()
    s.write_traces = False
        # Build a consistent evaluation corpus using public documents
    # and synthetic replacements for restricted documents.
    fixture_doc_ids = {
        "incident_runbook",
        "compensation_bands",
        "acquisition_plan",
    }

    chunks = load_directory(s.docs_dir, s.chunk_chars, s.chunk_overlap)

    # Exclude local copies of restricted documents.
    chunks = [chunk for chunk in chunks if chunk.doc_id not in fixture_doc_ids]

    # Add safe, synthetic versions used by the evaluation dataset.
    fixture_dir = ROOT / "evals" / "fixtures" / "docs"
    chunks.extend(load_directory(fixture_dir, s.chunk_chars, s.chunk_overlap))

    index = HybridIndex(chunks, settings=s)
    agent = RAGAgent(index, settings=s)
    cases = load(Path(a.dataset))

    rows = [judge(agent, c) for c in cases if c["expect"] != "skip"]  # 'skip' = retrieval-only cases
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)

    answered = [r for r in rows if r["grounded"] is not None]
    summary = {
        "provider": agent.llm.name, "cases": len(rows),
        "accuracy": round(sum(r["ok"] for r in rows) / len(rows), 3),
        "rbac_leaks": sum(r["leaked"] for r in rows),
        "groundedness": round(sum(bool(r["grounded"]) for r in answered) / max(1, len(answered)), 3),
        "avg_latency_ms": round(st.mean(r["ms"] for r in rows), 2),
        "avg_llm_calls": round(st.mean(r["calls"] for r in rows), 2),
        "avg_tokens": round(st.mean(r["tokens"] for r in rows)),
        "by_type": {t: f"{sum(x['ok'] for x in v)}/{len(v)}" for t, v in by_type.items()},
    }
    ablation = {}
    if a.ablation:
        for mode in ("bm25", "dense", "hybrid", "hybrid+rerank"):
            ablation[mode] = retrieval_metrics(index, cases, mode, a.ablation_k)

    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(json.dumps({"summary": summary, "ablation": ablation, "rows": rows}, indent=2))
    md = ["# Eval results", "", f"Provider: `{summary['provider']}` | cases: {summary['cases']}", "",
          "| Metric | Value |", "|---|---|"]
    for k in ("accuracy", "rbac_leaks", "groundedness", "avg_latency_ms", "avg_llm_calls", "avg_tokens"):
        md.append(f"| {k} | {summary[k]} |")
    md += ["", "| Case type | Passed |", "|---|---|"] + [f"| {t} | {v} |" for t, v in summary["by_type"].items()]
    if ablation:
        md += ["", f"Retrieval ablation (k={a.ablation_k}):", "", "| Strategy | Recall@k | MRR |", "|---|---|---|"]
        md += [f"| {m} | {v['recall@k']} | {v['mrr']} |" for m, v in ablation.items()]
    (out / "latest.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if a.verbose:
        for r in rows:
            if not r["ok"]:
                print("FAIL", r["id"], r["answer"])

    if summary["rbac_leaks"] > 0:
        print("\nFAIL: RBAC leakage detected")
        return 1
    if summary["accuracy"] < a.fail_under:
        print(f"\nFAIL: accuracy {summary['accuracy']} < {a.fail_under}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
