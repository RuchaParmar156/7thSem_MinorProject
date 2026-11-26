"""
pipeline/quiz_chain.py
----------------------
Modular Dynamic Quiz Generation and local evaluation pipeline.

Features
--------
- Reuses existing vector store, HybridRetriever / Searcher, and Groq LLM config.
- Topic-targeted retrieval OR stratified diverse sampling across a library.
- Strict Pydantic validation of 4-option MCQs, unique questions, valid answer
  indices, and source_url resolution from retrieved chunk metadata.
- Sequential, token-budgeted batch generation (default 3-5 questions/batch)
  with cumulative per-minute TPM pacing and graceful HTTP 413/429/JSON handling.
- Local Python quiz scoring (zero LLM calls).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from config.logging_config import get_logger
from config.settings import settings
from pipeline.rag_chain import (
    _build_llm,
    _format_llm_error,
    _is_oversized_or_rate_limit_error,
)
from prompts.quiz_templates import (
    QUIZ_GENERATION_PROMPT,
    QUIZ_SYSTEM_PROMPT,
    format_quiz_chunk,
    format_quiz_context,
)
from retrieval.hybrid_retriever import deduplicate_and_limit
from retrieval.searcher import SearchResult, _doc_to_result, get_searcher
from utils.helpers import count_tokens
from vectordb.vector_store import get_vector_store

logger = get_logger(__name__)

DifficultyLevel = Literal["easy", "medium", "hard"]

# ---------------------------------------------------------------------------
# Quiz-specific LLM constants
# (separate from RAG chatbot settings to avoid cross-contamination)
# ---------------------------------------------------------------------------
# openai/gpt-oss-20b spends ~290 reasoning tokens per 2-question batch at
# reasoning_effort="low". 2048 completion tokens gives ~1750 visible tokens
# (≈ 7000 chars), enough for 4–5 well-formatted MCQs.
_QUIZ_MAX_TOKENS = 2048
_QUIZ_REASONING_EFFORT = "low"
_QUIZ_RESPONSE_FORMAT = {"response_format": {"type": "json_object"}}

# Initial batch size tuned so reasoning + visible tokens fit in 2048 budget.
_DEFAULT_QUIZ_BATCH_SIZE = 2
_MAX_QUIZ_BATCH_SIZE = 3   # raised to 3 only after the first successful batch
_MIN_QUIZ_BATCH_SIZE = 2
_DEFAULT_TPM_SAFETY_LIMIT = 7500
# Stop the loop when this many consecutive batches fail JSON parsing.
_MAX_CONSECUTIVE_JSON_FAILURES = 2


# ---------------------------------------------------------------------------
# Quiz-specific LLM builder
# (separate from RAG _build_llm to avoid changing chatbot behaviour)
# ---------------------------------------------------------------------------

def _build_quiz_llm():
    """
    Build a Groq LLM instance tuned for quiz generation.

    Key differences from the RAG chatbot LLM:
    - ``max_tokens=2048`` (reasoning model spends ~290 tokens per 2-question
      batch at low effort; 2048 gives ~1750 visible tokens for well-formed JSON)
    - ``reasoning_effort="low"`` to minimise wasted reasoning budget
    - ``response_format={"type": "json_object"}`` via ``model_kwargs`` so Groq
      enforces valid JSON output directly
    - ``max_retries=0`` – we do our own graceful error handling
    """
    provider = settings.llm_provider
    if provider == "groq":
        from langchain_groq import ChatGroq  # noqa: PLC0415

        groq_kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "api_key": settings.active_api_key(),
            "max_tokens": _QUIZ_MAX_TOKENS,
            "max_retries": 0,
            "reasoning_effort": _QUIZ_REASONING_EFFORT,
            "model_kwargs": _QUIZ_RESPONSE_FORMAT,
        }
        logger.info(
            "Building quiz LLM | provider=groq | model=%s | max_tokens=%d | "
            "reasoning_effort=%s | response_format=%s",
            settings.llm_model,
            _QUIZ_MAX_TOKENS,
            _QUIZ_REASONING_EFFORT,
            _QUIZ_RESPONSE_FORMAT,
        )
        return ChatGroq(**groq_kwargs)

    # Fallback: use the standard RAG LLM for non-Groq providers (no json_object support)
    logger.warning(
        "Quiz LLM: provider %r does not have a quiz-specific builder; "
        "falling back to _build_llm().",
        provider,
    )
    return _build_llm()


# ---------------------------------------------------------------------------
# Pydantic schemas & result dataclasses
# ---------------------------------------------------------------------------

class QuizQuestion(BaseModel):
    """Validated multiple-choice question grounded in retrieved documentation."""

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=5)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str = Field(min_length=3)
    difficulty: DifficultyLevel
    topic: str = Field(default="General")
    source_chunk_id: str = Field(min_length=1)
    source_url: str = Field(min_length=1)

    @field_validator("correct_index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("correct_index must be an integer 0..3, not bool.")
        return value

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: list[str]) -> list[str]:
        cleaned = [str(opt).strip() for opt in value]
        if len(cleaned) != 4 or any(not opt for opt in cleaned):
            raise ValueError("Question must contain exactly 4 non-empty options.")
        normalized = [opt.casefold() for opt in cleaned]
        if len(set(normalized)) != 4:
            raise ValueError("All 4 answer options must be distinct.")
        return cleaned


class _RawQuizItem(BaseModel):
    """Intermediate schema parsed from LLM JSON output before metadata resolution."""

    question: str = Field(min_length=5)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str = Field(min_length=3)
    topic: str = Field(default="")
    source_chunk_id: str = Field(min_length=1)

    @field_validator("correct_index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("correct_index must be an integer 0..3, not bool.")
        return value


@dataclass
class QuizGenerationResult:
    """Structured outcome of a quiz generation run."""

    questions: list[QuizQuestion] = field(default_factory=list)
    library: str = ""
    topic: str = ""
    difficulty: str = "medium"
    requested_count: int = 0
    generated_count: int = 0
    batches_used: int = 0
    total_tokens_used: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class QuizQuestionEvaluation:
    """Per-question evaluation computed locally after submission."""

    question_id: str
    question: str
    options: list[str]
    selected_index: Optional[int]
    correct_index: int
    is_correct: bool
    is_unanswered: bool
    explanation: str
    source_url: str
    source_chunk_id: str
    topic: str
    difficulty: str


@dataclass
class QuizScoreResult:
    """Aggregate quiz score and per-question breakdown."""

    total_questions: int
    correct_answers: int
    incorrect_answers: int
    unanswered_questions: int
    percentage_score: float
    details: list[QuizQuestionEvaluation] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers: normalization, JSON parsing, validation & token budgeting
# ---------------------------------------------------------------------------

def _normalize_question_text(text: str) -> str:
    """Normalize question text for duplicate detection."""
    lowered = text.lower().strip()
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _ensure_chunk_id(chunk: SearchResult) -> SearchResult:
    """Guarantee a stable non-empty chunk_id on a SearchResult."""
    if getattr(chunk, "chunk_id", ""):
        return chunk
    digest = hashlib.sha1(chunk.text.encode("utf-8", errors="ignore")).hexdigest()[:10]
    chunk.chunk_id = f"chunk-{chunk.chunk_index}-{digest}"
    return chunk


def _extract_json_payload(raw_text: str) -> Any:
    """Extract and parse JSON from raw LLM output (handles optional markdown fences)."""
    text = raw_text.strip()
    # Strip <think>...</think> blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: locate outermost JSON object or array
        obj_start = text.find("{")
        obj_end = text.rfind("}")
        if obj_start != -1 and obj_end > obj_start:
            return json.loads(text[obj_start : obj_end + 1])
        arr_start = text.find("[")
        arr_end = text.rfind("]")
        if arr_start != -1 and arr_end > arr_start:
            return json.loads(text[arr_start : arr_end + 1])
        raise


def validate_quiz_items(
    raw_items: list[dict[str, Any]],
    chunk_map: dict[str, SearchResult],
    difficulty: DifficultyLevel,
    seen_questions: Optional[set[str]] = None,
    start_index: int = 1,
) -> tuple[list[QuizQuestion], list[str]]:
    """
    Validate raw parsed MCQ dicts against Pydantic rules, source chunk map,
    and duplicate-question checks. Resolves ``source_url`` from chunk metadata.
    """
    valid: list[QuizQuestion] = []
    warnings: list[str] = []
    seen = seen_questions if seen_questions is not None else set()

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            warnings.append(f"Skipped non-object item at index {idx}.")
            continue
        try:
            raw = _RawQuizItem.model_validate(item)
        except ValidationError as exc:
            warnings.append(f"Skipped invalid MCQ item {idx}: {exc.errors()[0]['msg']}")
            continue

        chunk = chunk_map.get(raw.source_chunk_id.strip())
        if chunk is None:
            warnings.append(
                f"Skipped question referencing unknown chunk_id={raw.source_chunk_id!r}."
            )
            continue

        resolved_url = (chunk.source_url or chunk.source_file or "").strip()
        if not resolved_url:
            warnings.append(
                f"Skipped question for chunk_id={chunk.chunk_id!r} with missing source_url."
            )
            continue

        norm_q = _normalize_question_text(raw.question)
        if not norm_q or norm_q in seen:
            warnings.append("Skipped duplicate question.")
            continue

        topic = raw.topic.strip() or chunk.topic or chunk.heading or chunk.library or "General"
        qid = f"q-{start_index + len(valid)}-{uuid.uuid4().hex[:6]}"

        try:
            validated = QuizQuestion(
                question_id=qid,
                question=raw.question.strip(),
                options=raw.options,
                correct_index=raw.correct_index,
                explanation=raw.explanation.strip(),
                difficulty=difficulty,
                topic=topic,
                source_chunk_id=chunk.chunk_id,
                source_url=resolved_url,
            )
        except ValidationError as exc:
            warnings.append(f"Skipped MCQ failing validation: {exc.errors()[0]['msg']}")
            continue

        seen.add(norm_q)
        valid.append(validated)

    return valid, warnings


def calculate_quiz_batch_budget(
    difficulty: str,
    library: str,
    topic: str,
    existing_questions_text: str,
    total_budget: Optional[int] = None,
    completion_allowance: Optional[int] = None,
    context_cap: Optional[int] = None,
) -> dict[str, int]:
    """
    Compute token budget for a single quiz-generation batch, accounting for
    system prompt, human template, existing question list, and completion
    allowance (including reasoning tokens).
    """
    total_cap = settings.total_request_token_budget if total_budget is None else total_budget
    # Use the quiz-specific completion budget (2048) so context space is calculated correctly.
    completion_tokens = (
        _QUIZ_MAX_TOKENS if completion_allowance is None else completion_allowance
    )
    cfg_context_cap = (
        min(settings.context_token_budget, 2400) if context_cap is None else context_cap
    )

    topic_clause = f" focused on '{topic}'" if topic else ""
    template_overhead_text = (
        QUIZ_SYSTEM_PROMPT
        + f"Generate 5 {difficulty} questions for {library}{topic_clause}."
        + existing_questions_text
    )
    prompt_overhead_tokens = count_tokens(template_overhead_text) + 32
    available_context_tokens = max(
        0, total_cap - prompt_overhead_tokens - completion_tokens
    )
    effective_context_budget = max(0, min(cfg_context_cap, available_context_tokens))

    # recommended_batch_size is advisory only; generate_quiz() uses _MIN/_MAX constants.
    if effective_context_budget >= 1800:
        recommended_batch_size = _MAX_QUIZ_BATCH_SIZE
    else:
        recommended_batch_size = _MIN_QUIZ_BATCH_SIZE

    return {
        "prompt_overhead_tokens": prompt_overhead_tokens,
        "completion_tokens": completion_tokens,
        "effective_context_budget": effective_context_budget,
        "recommended_batch_size": max(
            _MIN_QUIZ_BATCH_SIZE, min(_MAX_QUIZ_BATCH_SIZE, recommended_batch_size)
        ),
        "total_budget": total_cap,
    }


def select_quiz_chunks_within_budget(
    chunks: list[SearchResult],
    token_budget: int,
    max_chunks: int = 6,
) -> list[SearchResult]:
    """Select diverse chunks whose formatted quiz context fits within *token_budget*."""
    if not chunks or token_budget <= 0:
        return []

    selected: list[SearchResult] = []
    used_tokens = 0
    for chunk in chunks[:max_chunks]:
        chunk = _ensure_chunk_id(chunk)
        formatted = format_quiz_chunk(chunk)
        sep = 3 if selected else 0
        tok = count_tokens(formatted) + sep
        if used_tokens + tok <= token_budget:
            selected.append(chunk)
            used_tokens += tok

    return selected


# ---------------------------------------------------------------------------
# Local Python Quiz Scoring (zero LLM calls)
# ---------------------------------------------------------------------------

def score_quiz(
    questions: list[QuizQuestion],
    user_answers: dict[str, Optional[int]],
) -> QuizScoreResult:
    """
    Score a submitted quiz locally in Python without any LLM calls.

    Args:
        questions    : List of QuizQuestion objects.
        user_answers : Mapping of ``question_id -> selected option index (0..3) or None``.
    """
    correct = 0
    incorrect = 0
    unanswered = 0
    details: list[QuizQuestionEvaluation] = []

    for q in questions:
        sel = user_answers.get(q.question_id)
        if sel is None:
            unanswered += 1
            is_correct = False
            is_unanswered = True
        elif sel == q.correct_index:
            correct += 1
            is_correct = True
            is_unanswered = False
        else:
            incorrect += 1
            is_correct = False
            is_unanswered = False

        details.append(
            QuizQuestionEvaluation(
                question_id=q.question_id,
                question=q.question,
                options=q.options,
                selected_index=sel,
                correct_index=q.correct_index,
                is_correct=is_correct,
                is_unanswered=is_unanswered,
                explanation=q.explanation,
                source_url=q.source_url,
                source_chunk_id=q.source_chunk_id,
                topic=q.topic,
                difficulty=q.difficulty,
            )
        )

    total = len(questions)
    pct = round((100.0 * correct / total), 1) if total > 0 else 0.0

    return QuizScoreResult(
        total_questions=total,
        correct_answers=correct,
        incorrect_answers=incorrect,
        unanswered_questions=unanswered,
        percentage_score=pct,
        details=details,
    )


# ---------------------------------------------------------------------------
# Quiz Generation Pipeline
# ---------------------------------------------------------------------------

class QuizPipeline:
    """
    Sequential, token-budgeted MCQ generation pipeline backed by the existing
    vector store, retrieval layer, and Groq LLM configuration.
    """

    def __init__(
        self,
        llm: Any = None,
        searcher: Any = None,
        tpm_limit: int = _DEFAULT_TPM_SAFETY_LIMIT,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        # Build a quiz-specific LLM with higher token allowance and low reasoning effort.
        # This is separate from the RAG chatbot LLM and does not change settings.
        self._llm = llm or _build_quiz_llm()
        self._searcher = searcher
        self._tpm_limit = tpm_limit
        self._sleep_fn = sleep_fn

    def _get_searcher(self):
        if self._searcher is None:
            self._searcher = get_searcher()
        return self._searcher

    def retrieve_quiz_chunks(
        self,
        library: Optional[str] = None,
        topic: str = "",
        target_chunks: int = 12,
    ) -> list[SearchResult]:
        """
        Retrieve documentation chunks for quiz generation:
        - With a topic: uses existing hybrid/semantic retrieval + library filter.
        - Without a topic: performs stratified sampling across distinct pages/topics
          in the selected library from the existing vector store.
        """
        lib_filter = None if (not library or library == "All libraries") else library
        clean_topic = topic.strip()

        if clean_topic:
            if settings.hybrid_search_enabled:
                from retrieval.hybrid_retriever import get_hybrid_retriever  # noqa: PLC0415

                retriever = get_hybrid_retriever()
                docs = retriever.retrieve(
                    query=clean_topic,
                    k=target_chunks,
                    library_filter=lib_filter,
                    candidate_k=max(settings.hybrid_candidate_k, target_chunks * 2),
                    rerank=settings.reranker_enabled,
                    expand_context=False,
                )
            elif lib_filter:
                docs = self._get_searcher().search_by_library(
                    query=clean_topic, library=lib_filter, k=target_chunks
                )
            else:
                docs = self._get_searcher().search(query=clean_topic, k=target_chunks)

            return [_ensure_chunk_id(d) for d in deduplicate_and_limit(docs, target_chunks)]

        return self._sample_diverse_library_chunks(
            library=lib_filter, target_chunks=target_chunks
        )

    def _sample_diverse_library_chunks(
        self,
        library: Optional[str],
        target_chunks: int,
    ) -> list[SearchResult]:
        """Sample diverse, meaningful chunks across pages in the selected library."""
        try:
            store = get_vector_store()
            store._ensure_loaded()
            if store.backend == "chroma":
                col = store._store._collection  # type: ignore[attr-defined]
                where = {"library": {"$eq": library}} if library else None
                raw = col.get(where=where, include=["documents", "metadatas"])
                docs: list[str] = raw.get("documents") or []
                metas: list[dict[str, Any]] = raw.get("metadatas") or []

                by_page: dict[str, list[SearchResult]] = {}
                for text, meta in zip(docs, metas):
                    if not text or len(text.split()) < 40:
                        continue
                    from langchain_core.documents import Document  # noqa: PLC0415

                    sr = _ensure_chunk_id(_doc_to_result(Document(page_content=text, metadata=meta or {}), score=1.0))
                    page_key = sr.source_url or sr.source_file or sr.heading or sr.chunk_id
                    by_page.setdefault(page_key, []).append(sr)

                if by_page:
                    page_keys = list(by_page.keys())
                    random.shuffle(page_keys)
                    sampled: list[SearchResult] = []
                    round_idx = 0
                    while len(sampled) < target_chunks and round_idx < 4:
                        added_in_round = False
                        for pk in page_keys:
                            candidates = by_page[pk]
                            if round_idx < len(candidates):
                                if round_idx == 0:
                                    random.shuffle(candidates)
                                sampled.append(candidates[round_idx])
                                added_in_round = True
                                if len(sampled) >= target_chunks:
                                    break
                        if not added_in_round:
                            break
                        round_idx += 1

                    logger.info(
                        "Sampled %d diverse quiz chunk(s) across %d page(s) | library=%s",
                        len(sampled),
                        len(page_keys),
                        library or "ALL",
                    )
                    return deduplicate_and_limit(sampled, target_chunks)
        except Exception as exc:
            logger.warning("Diverse Chroma sampling failed (%s); falling back to searcher.", exc)

        # Fallback for non-Chroma stores
        fallback_queries = [
            "core concepts overview architecture",
            "examples usage syntax parameters",
            "best practices error handling",
        ]
        collected: list[SearchResult] = []
        per_q = max(3, target_chunks // len(fallback_queries))
        for q in fallback_queries:
            if library:
                collected.extend(self._get_searcher().search_by_library(q, library=library, k=per_q))
            else:
                collected.extend(self._get_searcher().search(q, k=per_q))
        return [_ensure_chunk_id(d) for d in deduplicate_and_limit(collected, target_chunks)]

    def generate_quiz(
        self,
        library: str = "All libraries",
        topic: str = "",
        difficulty: DifficultyLevel = "medium",
        num_questions: int = 5,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> QuizGenerationResult:
        """
        Generate a validated MCQ quiz sequentially in token-budgeted batches.
        Starts with 2-question batches (safe for reasoning models) and stops early
        after repeated consecutive JSON parse failures.
        """
        target_chunks = min(max(num_questions * 2, 10), 24)
        chunks = self.retrieve_quiz_chunks(
            library=library, topic=topic, target_chunks=target_chunks
        )
        if not chunks:
            return QuizGenerationResult(
                library=library,
                topic=topic,
                difficulty=difficulty,
                requested_count=num_questions,
                error=(
                    "⚠️ No documentation chunks were found for the selected library/topic. "
                    "Please check your knowledge base or try a broader topic."
                ),
            )

        collected: list[QuizQuestion] = []
        seen_questions: set[str] = set()
        all_warnings: list[str] = []
        batches_used = 0
        total_tokens_used = 0
        window_tokens = 0
        window_start = time.monotonic()
        consecutive_json_failures = 0

        # Allow a small safety cap on extra batches if validation filters some items.
        max_batches = max(4, (num_questions // _MIN_QUIZ_BATCH_SIZE) + 4)
        chunk_cursor = 0

        while len(collected) < num_questions and batches_used < max_batches:
            # Early-stop: abort if repeated consecutive JSON failures (saves API quota)
            if consecutive_json_failures >= _MAX_CONSECUTIVE_JSON_FAILURES:
                err = (
                    f"⚠️ Quiz generation stopped after {consecutive_json_failures} consecutive "
                    f"JSON parsing failures. {len(collected)} question(s) were generated. "
                    f"Try a different topic, difficulty, or reduce question count."
                )
                logger.error(err)
                return QuizGenerationResult(
                    questions=collected,
                    library=library,
                    topic=topic,
                    difficulty=difficulty,
                    requested_count=num_questions,
                    generated_count=len(collected),
                    batches_used=batches_used,
                    total_tokens_used=total_tokens_used,
                    warnings=all_warnings,
                    error=err,
                )

            remaining = num_questions - len(collected)
            existing_text = "\n".join(f"- {q.question}" for q in collected[-15:]) or "None"
            budget = calculate_quiz_batch_budget(
                difficulty=difficulty,
                library=library,
                topic=topic,
                existing_questions_text=existing_text,
            )
            # After first successful batch, allow up to 3 questions; always cap at remaining.
            if collected:
                batch_size = min(remaining, _MAX_QUIZ_BATCH_SIZE)
            else:
                batch_size = min(remaining, _MIN_QUIZ_BATCH_SIZE)

            # Rotate through retrieved chunks so each batch covers fresh material
            rotated = chunks[chunk_cursor:] + chunks[:chunk_cursor]
            batch_chunks = select_quiz_chunks_within_budget(
                rotated,
                token_budget=budget["effective_context_budget"],
                max_chunks=min(5, len(rotated)),
            )
            if not batch_chunks:
                all_warnings.append("Context token budget too small for any chunk.")
                break

            chunk_cursor = (chunk_cursor + len(batch_chunks)) % len(chunks)
            chunk_map = {c.chunk_id: c for c in batch_chunks}
            context_str = format_quiz_context(batch_chunks)

            topic_clause = f" on the topic '{topic.strip()}'" if topic.strip() else ""
            prompt_vars = {
                "num_questions": batch_size,
                "difficulty": difficulty,
                "library": library,
                "topic_clause": topic_clause,
                "existing_questions": existing_text,
                "context": context_str,
            }

            est_input_tokens = budget["prompt_overhead_tokens"] + count_tokens(context_str)
            # Use the quiz-specific 2048 completion budget for TPM accounting
            est_batch_total = est_input_tokens + _QUIZ_MAX_TOKENS

            # Respect cumulative per-minute TPM limit sequentially
            now = time.monotonic()
            elapsed_window = now - window_start
            if elapsed_window >= 60.0:
                window_tokens = 0
                window_start = now
            elif window_tokens + est_batch_total > self._tpm_limit and window_tokens > 0:
                wait_secs = min(60.0 - elapsed_window + 0.5, 61.0)
                logger.info(
                    "Quiz TPM pacing | window_tokens=%d + next=%d > limit=%d | waiting %.1fs",
                    window_tokens,
                    est_batch_total,
                    self._tpm_limit,
                    wait_secs,
                )
                if progress_callback:
                    progress_callback(
                        len(collected),
                        num_questions,
                        f"Pacing Groq TPM limit ({wait_secs:.0f}s)…",
                    )
                self._sleep_fn(wait_secs)
                window_tokens = 0
                window_start = time.monotonic()

            if progress_callback:
                progress_callback(
                    len(collected),
                    num_questions,
                    f"Generating batch {batches_used + 1} ({len(collected)}/{num_questions} ready)…",
                )

            logger.info(
                "Quiz batch %d | target=%d | chunks=%d | est_input_tokens=%d | "
                "completion_budget=%d | est_total_tokens=%d | consecutive_json_failures=%d",
                batches_used + 1,
                batch_size,
                len(batch_chunks),
                est_input_tokens,
                _QUIZ_MAX_TOKENS,
                est_batch_total,
                consecutive_json_failures,
            )

            batches_used += 1
            total_tokens_used += est_batch_total
            window_tokens += est_batch_total

            try:
                chain = QUIZ_GENERATION_PROMPT | self._llm
                raw_msg = chain.invoke(prompt_vars)
                raw_content = (
                    raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)
                )
                # Log finish_reason and token usage for diagnostics
                if hasattr(raw_msg, "response_metadata") and raw_msg.response_metadata:
                    meta = raw_msg.response_metadata
                    usage = meta.get("token_usage", {})
                    logger.info(
                        "Quiz batch %d LLM response | finish_reason=%s | "
                        "prompt_tokens=%s | completion_tokens=%s | reasoning_tokens=%s | "
                        "content_len=%d",
                        batches_used,
                        meta.get("finish_reason", "unknown"),
                        usage.get("prompt_tokens", "?"),
                        usage.get("completion_tokens", "?"),
                        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", "?"),
                        len(str(raw_content)),
                    )
            except Exception as exc:
                err_text = _format_llm_error(exc)
                logger.warning("Quiz batch %d failed: %s", batches_used, err_text)
                if _is_oversized_or_rate_limit_error(exc):
                    return QuizGenerationResult(
                        questions=collected,
                        library=library,
                        topic=topic,
                        difficulty=difficulty,
                        requested_count=num_questions,
                        generated_count=len(collected),
                        batches_used=batches_used,
                        total_tokens_used=total_tokens_used,
                        warnings=all_warnings,
                        error=err_text,
                    )
                all_warnings.append(f"Batch {batches_used} failed: {err_text}")
                consecutive_json_failures += 1
                continue

            try:
                parsed = _extract_json_payload(str(raw_content))
                raw_items = (
                    parsed.get("questions", []) if isinstance(parsed, dict) else parsed
                )
                if not isinstance(raw_items, list):
                    raise ValueError("JSON payload 'questions' must be a list.")
                consecutive_json_failures = 0  # reset on successful parse
            except Exception as exc:
                # Log the raw content to help diagnose truncation / format issues
                logger.warning(
                    "Batch %d invalid JSON (%s) | content_len=%d | content_tail=%r",
                    batches_used,
                    exc,
                    len(str(raw_content)),
                    str(raw_content)[-300:],
                )
                all_warnings.append(f"Batch {batches_used} returned invalid JSON: {exc}")
                consecutive_json_failures += 1
                continue

            valid_items, batch_warnings = validate_quiz_items(
                raw_items=raw_items,
                chunk_map=chunk_map,
                difficulty=difficulty,
                seen_questions=seen_questions,
                start_index=len(collected) + 1,
            )
            all_warnings.extend(batch_warnings)
            collected.extend(valid_items[:remaining])

        if len(collected) < num_questions and not any(
            "stopped after" in w for w in all_warnings
        ):
            all_warnings.append(
                f"Generated {len(collected)} of {num_questions} requested questions."
            )

        return QuizGenerationResult(
            questions=collected,
            library=library,
            topic=topic,
            difficulty=difficulty,
            requested_count=num_questions,
            generated_count=len(collected),
            batches_used=batches_used,
            total_tokens_used=total_tokens_used,
            warnings=all_warnings,
        )
