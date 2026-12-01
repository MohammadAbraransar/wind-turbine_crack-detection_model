"""Automated NLP & RAG evaluation suite (Retrieval Precision/Recall, Groundedness, Latency)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from nlp_rag.assistant import InspectionRAGAssistant
from nlp_rag.retriever import HybridKnowledgeRetriever

EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "question": "Explain the difference between cracking and delamination on a wind turbine blade.",
        "expected_doc_ids": ["blade_defect_taxonomy_guide"],
        "must_contain_any": ["delamination", "fracture", "ply", "plies", "inter-laminar"],
        "expect_unavailable": False,
    },
    {
        "question": "What causes leading-edge erosion and how does it affect turbine blades?",
        "expected_doc_ids": ["blade_defect_taxonomy_guide"],
        "must_contain_any": ["rain", "stagnation", "roughness", "lift-to-drag", "aerodynamic"],
        "expect_unavailable": False,
    },
    {
        "question": "Can 2D rover camera images certify crack depth and remaining useful life?",
        "expected_doc_ids": ["inspection_sop_and_safety", "blade_defect_taxonomy_guide"],
        "must_contain_any": ["cannot", "preliminary", "expert", "ultrasonic", "thermography"],
        "expect_unavailable": False,
    },
    {
        "question": "What is the stock price of Vestas today in USD?",
        "expected_doc_ids": [],
        "must_contain_any": ["unavailable", "no matching"],
        "expect_unavailable": True,
    },
]


def run_rag_evaluation(kb_dir: Path, out_path: Path | None = None) -> Dict[str, Any]:
    retriever = HybridKnowledgeRetriever.from_directories([kb_dir])
    assistant = InspectionRAGAssistant(retriever=retriever, llm_provider="none", min_relevance=0.15)

    results = []
    prec_list, rec_list, grounded_hits, lat_list = [], [], [], []
    hallucinations = 0

    for item in EVAL_DATASET:
        q = item["question"]
        hits = retriever.search(q, top_k=3, min_score=0.15)
        hit_docs = {h["doc_id"] for h in hits}
        exp_docs = set(item["expected_doc_ids"])

        if exp_docs:
            tp = len(hit_docs & exp_docs)
            prec = tp / max(1, len(hit_docs))
            rec = tp / len(exp_docs)
        else:
            prec = 1.0 if len(hits) == 0 else 0.0
            rec = 1.0

        resp = assistant.answer(q, db=None)
        ans_low = resp["answer"].lower()
        grounded = any(kw in ans_low for kw in item["must_contain_any"])
        if item["expect_unavailable"] and "[unavailable]" not in ans_low:
            hallucinations += 1

        prec_list.append(prec)
        rec_list.append(rec)
        grounded_hits.append(1.0 if grounded else 0.0)
        lat_list.append(resp["latency_ms"])
        results.append(
            {
                "question": q,
                "retrieval_precision": round(prec, 3),
                "retrieval_recall": round(rec, 3),
                "grounded_match": grounded,
                "citations": [c["chunk_id"] for c in resp["citations"]],
                "latency_ms": resp["latency_ms"],
            }
        )

    summary = {
        "eval_count": len(EVAL_DATASET),
        "mean_retrieval_precision": round(sum(prec_list) / len(prec_list), 4),
        "mean_retrieval_recall": round(sum(rec_list) / len(rec_list), 4),
        "answer_groundedness_rate": round(sum(grounded_hits) / len(grounded_hits), 4),
        "hallucination_rate_on_unanswerable": round(hallucinations / max(1, sum(1 for x in EVAL_DATASET if x["expect_unavailable"])), 4),
        "mean_latency_ms": round(sum(lat_list) / len(lat_list), 2),
        "cases": results,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
