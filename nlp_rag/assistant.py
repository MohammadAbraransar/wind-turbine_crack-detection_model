"""Grounded Wind Turbine Inspection NLP & RAG Assistant (Phase 9)."""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from nlp_rag.retriever import HybridKnowledgeRetriever

logger = logging.getLogger("nlp_rag")

SYSTEM_INSTRUCTIONS = """You are an industrial wind turbine blade inspection engineering assistant.
STRICT FACTUALITY RULES:
1. Distinguish clearly between:
   - [VERIFIED INSPECTION FACT] (exact counts, IDs, timestamps, confidences from database records)
   - [AI PRELIMINARY ASSESSMENT] (uncalibrated visual severity triage requiring expert review)
   - [GENERAL ENGINEERING REFERENCE] (cited from retrieved technical KB documents as [source: <chunk_id>])
   - [UNAVAILABLE] (if requested records, measurements, or documentation are missing)
2. NEVER fabricate defect counts, confidence scores, physical measurements (mm/cm crack depth), model metrics, or citations.
3. If the information is not present in the provided database tool results or retrieved KB chunks, explicitly state it is unavailable.
"""


class InspectionDatabaseTools:
    """Deterministic SQL-backed tool functions for zero-hallucination inspection queries."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_overview_facts(self) -> Dict[str, Any]:
        from backend.db.models import DefectRecord, InspectionSession, ModelVersionRecord

        sessions = self.db.query(InspectionSession).order_by(InspectionSession.started_at.desc()).all()
        defects = self.db.query(DefectRecord).all()
        models = self.db.query(ModelVersionRecord).order_by(ModelVersionRecord.created_at.desc()).all()

        cat_counts = Counter(d.category for d in defects)
        sev_counts = Counter(d.preliminary_severity for d in defects)
        review_sessions = [
            s.session_code for s in sessions if s.review_status in ("pending_review", "expert_review_required")
        ]
        latest = sessions[0] if sessions else None
        active_model = next((m for m in models if m.is_active), models[0] if models else None)

        return {
            "total_inspections": len(sessions),
            "total_defect_records": len(defects),
            "defect_category_counts": dict(cat_counts),
            "severity_distribution": dict(sev_counts),
            "sessions_requiring_review": review_sessions,
            "latest_inspection": {
                "session_code": latest.session_code,
                "turbine_id": latest.turbine_id,
                "started_at": latest.started_at.isoformat() if latest.started_at else None,
                "status": latest.status,
                "review_status": latest.review_status,
            } if latest else None,
            "active_model": {
                "version": active_model.version,
                "architecture": active_model.architecture,
                "metrics": active_model.metrics_json,
            } if active_model else None,
        }

    def get_high_severity_defects(self, limit: int = 20) -> List[Dict[str, Any]]:
        from backend.db.models import DefectRecord, InspectionSession

        rows = (
            self.db.query(DefectRecord, InspectionSession.session_code)
            .join(InspectionSession, DefectRecord.session_id == InspectionSession.id)
            .filter(DefectRecord.preliminary_severity.in_(["High", "Critical"]))
            .order_by(DefectRecord.detected_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "session_code": sc,
                "tracking_id": d.tracking_id,
                "category": d.category,
                "confidence": d.confidence,
                "preliminary_severity": d.preliminary_severity,
                "requires_expert_review": d.requires_expert_review,
                "detected_at": d.detected_at.isoformat() if d.detected_at else None,
            }
            for d, sc in rows
        ]

    def compare_latest_two_sessions(self) -> Dict[str, Any]:
        from backend.db.models import DefectRecord, InspectionSession

        sessions = self.db.query(InspectionSession).order_by(InspectionSession.started_at.desc()).limit(2).all()
        if len(sessions) < 2:
            return {"comparable": False, "reason": "Fewer than two inspection sessions exist in the database."}
        curr, prev = sessions[0], sessions[1]
        curr_defs = self.db.query(DefectRecord).filter(DefectRecord.session_id == curr.id).all()
        prev_defs = self.db.query(DefectRecord).filter(DefectRecord.session_id == prev.id).all()
        return {
            "comparable": True,
            "current": {
                "session_code": curr.session_code,
                "defect_count": len(curr_defs),
                "categories": dict(Counter(d.category for d in curr_defs)),
            },
            "previous": {
                "session_code": prev.session_code,
                "defect_count": len(prev_defs),
                "categories": dict(Counter(d.category for d in prev_defs)),
            },
            "delta_defects": len(curr_defs) - len(prev_defs),
        }


class InspectionRAGAssistant:
    """Grounded inspection assistant combining SQL DB facts, hybrid KB retrieval, and LLM synthesis."""

    def __init__(
        self,
        retriever: HybridKnowledgeRetriever,
        llm_provider: str = "gemini",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-2.5-flash",
        openai_api_key: str = "",
        openai_base_url: str = "",
        openai_model: str = "",
        top_k: int = 5,
        min_relevance: float = 0.18,
        max_history_turns: int = 8,
    ) -> None:
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.openai_api_key = openai_api_key
        self.openai_base_url = openai_base_url
        self.openai_model = openai_model
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.max_history_turns = max_history_turns

    def answer(
        self,
        question: str,
        db: Optional[Session] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        db_facts: Dict[str, Any] = {}
        high_sev: List[Dict[str, Any]] = []
        comparison: Dict[str, Any] = {}
        if db is not None:
            tools = InspectionDatabaseTools(db)
            db_facts = tools.get_overview_facts()
            high_sev = tools.get_high_severity_defects()
            comparison = tools.compare_latest_two_sessions()

        kb_hits = self.retriever.search(question, top_k=self.top_k, min_score=self.min_relevance)
        citations = [
            {
                "chunk_id": h["chunk_id"],
                "title": h["title"],
                "section": h["section"],
                "score": h["score"],
            }
            for h in kb_hits
        ]

        # Build verified context payload
        context_payload = {
            "database_facts": db_facts,
            "high_severity_defects": high_sev,
            "session_comparison": comparison,
            "retrieved_kb_chunks": kb_hits,
        }

        used_llm = False
        llm_error: Optional[str] = None
        bounded_history = (history or [])[-(self.max_history_turns * 2) :]

        answer_text: Optional[str] = None
        if self.llm_provider == "gemini" and self.gemini_api_key:
            try:
                from google import genai

                client = genai.Client(api_key=self.gemini_api_key)
                prompt = self._build_prompt(question, context_payload, bounded_history)
                resp = client.models.generate_content(model=self.gemini_model, contents=prompt)
                if getattr(resp, "text", None):
                    answer_text = resp.text.strip()
                    used_llm = True
            except Exception as exc:
                llm_error = str(exc)
                logger.warning("Gemini API call failed, falling back to deterministic grounded response: %s", exc)

        elif self.llm_provider == "openai" and self.openai_api_key and self.openai_model:
            try:
                from openai import OpenAI

                client = OpenAI(
                    api_key=self.openai_api_key,
                    base_url=self.openai_base_url or None,
                )
                prompt = self._build_prompt(question, context_payload, bounded_history)
                resp = client.chat.completions.create(
                    model=self.openai_model,
                    messages=[
                        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                )
                answer_text = (resp.choices[0].message.content or "").strip()
                used_llm = bool(answer_text)
            except Exception as exc:
                llm_error = str(exc)
                logger.warning("OpenAI-compatible API call failed, falling back to deterministic synthesis: %s", exc)

        if not answer_text:
            answer_text = self._deterministic_grounded_synthesis(question, db_facts, high_sev, comparison, kb_hits)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer": answer_text,
            "citations": citations,
            "used_external_llm": used_llm,
            "llm_provider": self.llm_provider if used_llm else "deterministic_grounded_engine",
            "llm_fallback_reason": llm_error,
            "db_facts_used": bool(db_facts),
            "latency_ms": latency_ms,
        }

    def _build_prompt(self, question: str, ctx: Dict[str, Any], history: List[Dict[str, str]]) -> str:
        hist_str = "\n".join(f"{m.get('role','user').upper()}: {m.get('content','')}" for m in history)
        return (
            f"{SYSTEM_INSTRUCTIONS}\n\n"
            f"CONVERSATION HISTORY:\n{hist_str or 'None'}\n\n"
            f"VERIFIED CONTEXT:\n{ctx}\n\n"
            f"USER QUESTION: {question}\n"
        )

    def _deterministic_grounded_synthesis(
        self,
        question: str,
        db_facts: Dict[str, Any],
        high_sev: List[Dict[str, Any]],
        comparison: Dict[str, Any],
        kb_hits: List[Dict[str, Any]],
    ) -> str:
        """Zero-hallucination grounded synthesis from verified DB queries & retrieved KB chunks."""
        q = question.lower()
        sections: List[str] = []

        is_db_query = any(
            k in q
            for k in (
                "inspection",
                "crack",
                "defect",
                "severity",
                "high",
                "critical",
                "compare",
                "review",
                "model",
                "frequent",
                "summary",
                "how many",
                "trend",
            )
        )

        if is_db_query and db_facts:
            tot_insp = db_facts.get("total_inspections", 0)
            tot_def = db_facts.get("total_defect_records", 0)
            cats = db_facts.get("defect_category_counts", {})
            sevs = db_facts.get("severity_distribution", {})
            sections.append(
                f"**[VERIFIED INSPECTION FACT]** Database contains `{tot_insp}` inspection session(s) "
                f"and `{tot_def}` recorded defect observation(s). "
                f"Category breakdown: {cats or 'None recorded'}. "
                f"Severity breakdown: {sevs or 'None recorded'}."
            )
            if "frequent" in q and cats:
                top_cat, top_cnt = max(cats.items(), key=lambda kv: kv[1])
                sections.append(
                    f"**[VERIFIED INSPECTION FACT]** Most frequent defect category: `{top_cat}` ({top_cnt} record(s))."
                )
            if ("high" in q or "critical" in q or "severity" in q):
                if high_sev:
                    items = ", ".join(
                        f"{d['tracking_id']} ({d['category']}, conf={d['confidence']:.2f}, sev={d['preliminary_severity']})"
                        for d in high_sev[:5]
                    )
                    sections.append(f"**[AI PRELIMINARY ASSESSMENT]** High/Critical suspected defects: {items}. All require expert review.")
                else:
                    sections.append("**[VERIFIED INSPECTION FACT]** No High or Critical severity defects are currently recorded.")
            if "compare" in q:
                if comparison.get("comparable"):
                    c, p = comparison["current"], comparison["previous"]
                    sections.append(
                        f"**[VERIFIED INSPECTION FACT]** Comparison `{c['session_code']}` ({c['defect_count']} defects) "
                        f"vs `{p['session_code']}` ({p['defect_count']} defects): delta = {comparison['delta_defects']:+d}."
                    )
                else:
                    sections.append(f"**[UNAVAILABLE]** {comparison.get('reason', 'Comparison unavailable.')}")
            if "review" in q:
                revs = db_facts.get("sessions_requiring_review", [])
                sections.append(
                    f"**[VERIFIED INSPECTION FACT]** Sessions requiring expert review: {revs or 'None'}."
                )
            if "model" in q or "evaluation" in q:
                am = db_facts.get("active_model")
                if am:
                    sections.append(
                        f"**[VERIFIED INSPECTION FACT]** Active model `{am['version']}` ({am['architecture']}), metrics: {am['metrics']}."
                    )
                else:
                    sections.append("**[UNAVAILABLE]** No trained model evaluation record is stored in the database yet.")

        if kb_hits:
            kb_lines = ["**[GENERAL ENGINEERING REFERENCE]**"]
            for h in kb_hits[:3]:
                snippet = " ".join(h["content"].strip().splitlines())[:420]
                kb_lines.append(f"- {snippet} `[source: {h['chunk_id']}]`")
            sections.append("\n".join(kb_lines))

        if not sections:
            return (
                "**[UNAVAILABLE]** No matching verified inspection records or approved technical knowledge chunks "
                "meet the relevance threshold to answer this question reliably."
            )
        return "\n\n".join(sections)
