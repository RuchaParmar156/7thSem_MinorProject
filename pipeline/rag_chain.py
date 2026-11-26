"""
pipeline/rag_chain.py
---------------------
Multi-document RAG pipeline implemented as a LangGraph StateGraph.

Architecture
------------
  condense_question
        ↓
  hybrid_retrieve       (BM25 + semantic → RRF → cross-encoder rerank → context expand → top_k cap)
        ↓
  multi_hop             (checks context sufficiency; generates sub-query & re-retrieves
                         up to settings.multi_hop_max_hops times if context is thin,
                         then deduplicates & enforces top_k)
        ↓
  generate              (token budget enforcement → multi-doc synthesis prompt → grounded, cited answer)

LLM Providers : Groq (default), OpenAI, Anthropic – selected via .env.

Dependencies  : langchain-core, langchain-community, langgraph,
                retrieval.hybrid_retriever, retrieval.searcher,
                prompts.templates, utils.helpers, config.settings, config.logging_config
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Optional, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

from config.logging_config import get_logger
from config.settings import settings
from prompts.templates import (
    CONDENSE_PROMPT,
    MULTI_HOP_PROMPT,
    RAG_CHAT_PROMPT,
    RAG_SYSTEM_PROMPT,
    format_context,
    format_context_entry,
)
from retrieval.hybrid_retriever import deduplicate_and_limit
from retrieval.searcher import SearchResult, get_searcher
from utils.helpers import count_tokens

logger = get_logger(__name__)

_NO_AVAILABLE_DOCS_MSG = "⚠️ This information is not available in the ingested documentation."


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""

    answer: str
    sources: list[SearchResult] = field(default_factory=list)
    standalone_question: str = ""
    context: str = ""
    elapsed_seconds: float = 0.0
    model: str = ""
    retrieved_count: int = 0
    hops_used: int = 0


# ---------------------------------------------------------------------------
# LangGraph state schema
# ---------------------------------------------------------------------------

class RAGState(TypedDict, total=False):
    """Mutable state dict passed between LangGraph nodes."""

    question: str
    chat_history: list[BaseMessage]
    standalone_question: str
    retrieved_docs: list[SearchResult]
    context: str
    answer: str
    library_filter: Optional[str]
    hop_count: int          # number of multi-hop retrieval iterations completed
    error_message: str      # populated when a graceful LLM error short-circuits


# ---------------------------------------------------------------------------
# Token budgeting, history trimming & error handling helpers
# ---------------------------------------------------------------------------

def trim_chat_history(
    chat_history: Optional[list[BaseMessage]],
    max_messages: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> list[BaseMessage]:
    """
    Keep only the most recent conversation messages that fit within both
    ``max_messages`` and ``max_tokens`` while preserving chronological order.
    """
    if not chat_history:
        return []

    msg_limit = settings.max_history_messages if max_messages is None else max_messages
    tok_limit = settings.history_token_budget if max_tokens is None else max_tokens
    if msg_limit <= 0 or tok_limit <= 0:
        return []

    recent = list(chat_history[-msg_limit:])
    kept_reversed: list[BaseMessage] = []
    used_tokens = 0

    for msg in reversed(recent):
        msg_tokens = count_tokens(str(msg.content)) + 6
        if used_tokens + msg_tokens > tok_limit:
            break
        kept_reversed.append(msg)
        used_tokens += msg_tokens

    return list(reversed(kept_reversed))


def calculate_request_budget(
    question: str,
    chat_history: Optional[list[BaseMessage]] = None,
    context_budget: Optional[int] = None,
    total_budget: Optional[int] = None,
    completion_allowance: Optional[int] = None,
) -> dict[str, int]:
    """
    Calculate the token budget for a generation request, accounting for the
    system prompt, question, conversation history, and completion allowance
    (including reasoning tokens).
    """
    system_base = RAG_SYSTEM_PROMPT.replace("{context}", "")
    system_tokens = count_tokens(system_base) + 16
    question_tokens = count_tokens(question) + 6
    history_tokens = sum(count_tokens(str(m.content)) + 6 for m in (chat_history or []))
    completion_tokens = (
        settings.llm_max_tokens if completion_allowance is None else completion_allowance
    )
    total_cap = (
        settings.total_request_token_budget if total_budget is None else total_budget
    )
    cfg_context_budget = (
        settings.context_token_budget if context_budget is None else context_budget
    )

    overhead_tokens = system_tokens + question_tokens + history_tokens + completion_tokens
    available_for_context = max(0, total_cap - overhead_tokens)
    effective_context_budget = max(0, min(cfg_context_budget, available_for_context))

    return {
        "system_tokens": system_tokens,
        "question_tokens": question_tokens,
        "history_tokens": history_tokens,
        "completion_tokens": completion_tokens,
        "overhead_tokens": overhead_tokens,
        "available_for_context": available_for_context,
        "effective_context_budget": effective_context_budget,
        "total_budget": total_cap,
    }


def _truncate_doc_to_budget(doc: SearchResult, token_budget: int) -> Optional[SearchResult]:
    """Truncate a single SearchResult's text so its formatted block fits within *token_budget*."""
    if token_budget <= 0:
        return None
    header_only = format_context_entry(replace(doc, text=""), 1)
    header_tokens = count_tokens(header_only)
    text_budget = token_budget - header_tokens
    if text_budget <= 16:
        return None

    # Binary search on character index so truncation stays accurate for any tokenizer.
    raw_text = doc.text
    lo, hi = 0, len(raw_text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate_text = raw_text[:mid].rstrip()
        if mid < len(raw_text):
            candidate_text += "…"
        if count_tokens(candidate_text) <= text_budget:
            best = candidate_text
            lo = mid + 1
        else:
            hi = mid - 1

    if not best:
        return None
    return replace(doc, text=best)


def select_chunks_within_budget(
    docs: list[SearchResult],
    token_budget: int,
    top_k: Optional[int] = None,
    min_score: float = 0.0,
) -> list[SearchResult]:
    """
    Filter, deduplicate, rank by relevance, enforce ``top_k``, and select the
    highest-relevance chunks whose formatted context fits within ``token_budget``.
    """
    if not docs or token_budget <= 0:
        return []

    eligible = [d for d in docs if getattr(d, "score", 0.0) >= min_score]
    if not eligible:
        return []

    cap = len(eligible) if top_k is None else top_k
    candidates = deduplicate_and_limit(eligible, k=cap)

    selected: list[SearchResult] = []
    used_tokens = 0

    for doc in candidates:
        next_index = len(selected) + 1
        entry_str = format_context_entry(doc, next_index)
        sep_tokens = 3 if selected else 0
        entry_tokens = count_tokens(entry_str) + sep_tokens
        if used_tokens + entry_tokens <= token_budget:
            selected.append(doc)
            used_tokens += entry_tokens

    if not selected and candidates:
        truncated = _truncate_doc_to_budget(candidates[0], token_budget)
        if truncated is not None:
            selected.append(truncated)

    return selected


def _extract_status_and_message(exc: Exception) -> tuple[Optional[int], str]:
    """Inspect an exception chain for an HTTP status code and combined message."""
    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    messages: list[str] = []
    status_code: Optional[int] = None

    while queue:
        cur = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        messages.append(str(cur))

        if status_code is None:
            sc = getattr(cur, "status_code", None)
            if isinstance(sc, int):
                status_code = sc
            else:
                resp = getattr(cur, "response", None)
                rsc = getattr(resp, "status_code", None)
                if isinstance(rsc, int):
                    status_code = rsc

        if getattr(cur, "__cause__", None) is not None:
            queue.append(cur.__cause__)  # type: ignore[arg-type]
        if getattr(cur, "__context__", None) is not None:
            queue.append(cur.__context__)  # type: ignore[arg-type]

    combined = " | ".join(m for m in messages if m)
    if status_code is None:
        lower = combined.lower()
        if "413" in lower or "payload too large" in lower or "request too large" in lower:
            status_code = 413
        elif "429" in lower or "too many requests" in lower or "rate_limit_exceeded" in lower:
            status_code = 429
    return status_code, combined


def _is_oversized_or_rate_limit_error(exc: Exception) -> bool:
    """Return True if *exc* represents an HTTP 413 or 429 error."""
    status_code, combined = _extract_status_and_message(exc)
    lower = combined.lower()
    return status_code in (413, 429) or "rate_limit_exceeded" in lower or "request too large" in lower


def _format_llm_error(exc: Exception) -> str:
    """Return a clean, user-facing message for LLM provider errors (especially 413/429)."""
    status_code, combined = _extract_status_and_message(exc)
    lower = combined.lower()

    is_oversized = (
        status_code == 413
        or "request too large" in lower
        or "payload too large" in lower
        or ("tokens per minute" in lower and "requested" in lower)
    )
    if is_oversized:
        logger.error("LLM request rejected as oversized (HTTP %s): %s", status_code or 413, combined)
        return (
            "⚠️ The request exceeded the LLM provider's token-per-minute limit (HTTP 413). "
            "Please ask a shorter question, clear older chat history, or reduce "
            "`CONTEXT_TOKEN_BUDGET` / `RETRIEVAL_TOP_K`."
        )

    if status_code == 429 or "rate_limit" in lower or "too many requests" in lower:
        logger.error("LLM rate limit reached (HTTP %s): %s", status_code or 429, combined)
        return (
            "⚠️ The LLM provider rate limit was reached (HTTP 429). "
            "Please wait a moment and try again."
        )

    logger.error("LLM invocation failed: %s", combined, exc_info=True)
    return "⚠️ An error occurred while generating the response. Please try again later."


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _build_llm():
    """
    Instantiate the LLM based on settings.llm_provider.

    Returns:
        LangChain chat model instance.

    Raises:
        ValueError: If the configured provider is unknown.
        ImportError: If the required provider package is not installed.
    """
    provider = settings.llm_provider
    model = settings.llm_model
    temperature = settings.llm_temperature
    api_key = settings.active_api_key()

    logger.info(
        "Building LLM | provider=%s | model=%s | max_tokens=%d | max_retries=%d",
        provider,
        model,
        settings.llm_max_tokens,
        settings.llm_max_retries,
    )

    if provider == "groq":
        # pyrefly: ignore [missing-import]
        from langchain_groq import ChatGroq  # noqa: PLC0415

        groq_kwargs: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "api_key": api_key,
            "max_tokens": settings.llm_max_tokens,
            "max_retries": settings.llm_max_retries,
        }
        if settings.llm_reasoning_effort:
            groq_kwargs["reasoning_effort"] = settings.llm_reasoning_effort
        return ChatGroq(**groq_kwargs)

    if provider == "openai":
        from langchain_openai import ChatOpenAI  # noqa: PLC0415

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_tokens=settings.llm_max_tokens,
            max_retries=settings.llm_max_retries,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # noqa: PLC0415

        return ChatAnthropic(
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_tokens=settings.llm_max_tokens,
            max_retries=settings.llm_max_retries,
        )

    raise ValueError(f"Unknown LLM provider: {provider!r}")


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    Full multi-document RAG pipeline implemented as a LangGraph StateGraph.

    Retrieval uses hybrid BM25 + semantic search with RRF fusion and
    cross-encoder reranking.  Multi-hop retrieval runs automatically when
    the initial context is insufficient, followed by strict top_k and
    token-budget selection.
    """

    def __init__(
        self,
        library_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self.library_filter = library_filter
        self.top_k = top_k or settings.retrieval_top_k
        self._llm = _build_llm()
        self._searcher = get_searcher()
        self._graph = self._build_graph()
        logger.info(
            "RAGPipeline ready | provider=%s | model=%s | top_k=%d | context_budget=%d | max_tokens=%d | hybrid=%s | multi_hop=%s",
            settings.llm_provider,
            settings.llm_model,
            self.top_k,
            settings.context_token_budget,
            settings.llm_max_tokens,
            settings.hybrid_search_enabled,
            settings.multi_hop_enabled,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(
        self,
        question: str,
        chat_history: Optional[list[BaseMessage]] = None,
        library_filter: Optional[str] = None,
    ) -> RAGResponse:
        """Run the full RAG pipeline for a single question."""
        t0 = time.monotonic()
        trimmed_history = trim_chat_history(chat_history)
        initial_state: RAGState = {
            "question": question,
            "chat_history": trimmed_history,
            "standalone_question": "",
            "retrieved_docs": [],
            "context": "",
            "answer": "",
            "library_filter": library_filter or self.library_filter,
            "hop_count": 0,
            "error_message": "",
        }

        try:
            final_state: RAGState = self._graph.invoke(
                initial_state,
                config=RunnableConfig(recursion_limit=15),
            )
        except Exception as exc:
            return RAGResponse(
                answer=_format_llm_error(exc),
                elapsed_seconds=time.monotonic() - t0,
                model=settings.llm_model,
            )

        sources = final_state.get("retrieved_docs", [])
        return RAGResponse(
            answer=final_state.get("answer", "I couldn't generate a response."),
            sources=sources,
            standalone_question=final_state.get("standalone_question", question),
            context=final_state.get("context", ""),
            elapsed_seconds=time.monotonic() - t0,
            model=settings.llm_model,
            retrieved_count=len(sources),
            hops_used=final_state.get("hop_count", 0),
        )

    def stream_response(
        self,
        question: str,
        chat_history: Optional[list[BaseMessage]] = None,
        library_filter: Optional[str] = None,
    ) -> tuple[Iterator[str], RAGResponse]:
        """
        Execute retrieval and token budgeting ONCE, then stream the LLM response
        while populating the returned :class:`RAGResponse` with exact matching sources.
        """
        t0 = time.monotonic()
        lib_filter = library_filter or self.library_filter
        trimmed_history = trim_chat_history(chat_history)

        try:
            standalone = self._condense(question, trimmed_history)
        except Exception as exc:
            err_msg = _format_llm_error(exc)
            resp = RAGResponse(
                answer=err_msg,
                standalone_question=question,
                elapsed_seconds=time.monotonic() - t0,
                model=settings.llm_model,
            )
            return iter([err_msg]), resp

        docs = self._retrieve(standalone, lib_filter)
        hops_used = 0
        if settings.multi_hop_enabled:
            docs, hops_used = self._run_multi_hop(standalone, docs, lib_filter)

        prepared = self._prepare_generation(standalone, docs, trimmed_history)
        selected_docs: list[SearchResult] = prepared["selected_docs"]
        context: str = prepared["context"]

        response = RAGResponse(
            answer="",
            sources=selected_docs,
            standalone_question=standalone,
            context=context,
            elapsed_seconds=0.0,
            model=settings.llm_model,
            retrieved_count=len(selected_docs),
            hops_used=hops_used,
        )

        if prepared["no_context"]:
            response.answer = _NO_AVAILABLE_DOCS_MSG
            response.elapsed_seconds = time.monotonic() - t0
            return iter([_NO_AVAILABLE_DOCS_MSG]), response

        chain = RAG_CHAT_PROMPT | self._llm | StrOutputParser()

        def _token_generator() -> Iterator[str]:
            chunks: list[str] = []
            try:
                for token in chain.stream(
                    {
                        "context": context,
                        "question": standalone,
                        "chat_history": prepared["trimmed_history"],
                    }
                ):
                    chunks.append(token)
                    yield token
            except Exception as exc:
                err_msg = _format_llm_error(exc)
                if chunks:
                    err_msg = f"\n\n{err_msg}"
                chunks.append(err_msg)
                yield err_msg
            finally:
                response.answer = "".join(chunks)
                response.elapsed_seconds = time.monotonic() - t0

        return _token_generator(), response

    def stream(
        self,
        question: str,
        chat_history: Optional[list[BaseMessage]] = None,
        library_filter: Optional[str] = None,
    ) -> Iterator[str]:
        """Stream the RAG answer token-by-token."""
        token_iter, _ = self.stream_response(
            question=question,
            chat_history=chat_history,
            library_filter=library_filter,
        )
        yield from token_iter

    # ------------------------------------------------------------------
    # LangGraph node functions
    # ------------------------------------------------------------------

    def _node_condense(self, state: RAGState) -> RAGState:
        """Node 1: Condense chat history into a standalone question."""
        question = state["question"]
        history = trim_chat_history(state.get("chat_history", []))
        state["chat_history"] = history

        if not history:
            state["standalone_question"] = question
            return state

        logger.debug("Condensing question with %d history messages.", len(history))
        try:
            state["standalone_question"] = self._condense(question, history)
        except Exception as exc:
            if _is_oversized_or_rate_limit_error(exc):
                state["error_message"] = _format_llm_error(exc)
                state["standalone_question"] = question
            else:
                logger.warning("Question condensing failed (%s); using raw question.", exc)
                state["standalone_question"] = question
        return state

    def _node_retrieve(self, state: RAGState) -> RAGState:
        """Node 2: Hybrid retrieval (BM25 + semantic → RRF → rerank → expand → top_k)."""
        if state.get("error_message"):
            return state

        standalone = state.get("standalone_question") or state["question"]
        lib_filter = state.get("library_filter")

        docs = self._retrieve(standalone, lib_filter)
        state["retrieved_docs"] = docs

        logger.info("Retrieved %d chunk(s) for: %r", len(docs), standalone[:80])
        return state

    def _node_multi_hop(self, state: RAGState) -> RAGState:
        """Node 3: Multi-hop retrieval when initial context is thin."""
        if state.get("error_message") or not settings.multi_hop_enabled:
            return state

        results = state.get("retrieved_docs", [])
        question = state.get("standalone_question") or state["question"]
        lib_filter = state.get("library_filter")

        merged, hop_count = self._run_multi_hop(question, results, lib_filter)
        state["retrieved_docs"] = merged
        state["hop_count"] = hop_count
        return state

    def _node_generate(self, state: RAGState) -> RAGState:
        """Node 4: Enforce token budget, format context, and generate a cited answer."""
        if state.get("error_message"):
            state["answer"] = state["error_message"]
            state["retrieved_docs"] = []
            state["context"] = ""
            return state

        docs = state.get("retrieved_docs", [])
        question = state.get("standalone_question") or state["question"]
        history = state.get("chat_history", [])

        prepared = self._prepare_generation(question, docs, history)
        state["retrieved_docs"] = prepared["selected_docs"]
        state["context"] = prepared["context"]

        if prepared["no_context"]:
            state["answer"] = _NO_AVAILABLE_DOCS_MSG
            return state

        chain = RAG_CHAT_PROMPT | self._llm | StrOutputParser()
        try:
            answer = chain.invoke(
                {
                    "context": prepared["context"],
                    "question": question,
                    "chat_history": prepared["trimmed_history"],
                }
            )
        except Exception as exc:
            state["answer"] = _format_llm_error(exc)
            return state

        state["answer"] = answer
        logger.info(
            "Answer generated (%d chars) | hops=%d | sources=%d.",
            len(answer),
            state.get("hop_count", 0),
            len(state["retrieved_docs"]),
        )
        return state

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self) -> StateGraph:
        """Assemble the LangGraph StateGraph."""
        graph = StateGraph(RAGState)

        graph.add_node("condense_question", self._node_condense)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("multi_hop", self._node_multi_hop)
        graph.add_node("generate", self._node_generate)

        graph.set_entry_point("condense_question")
        graph.add_edge("condense_question", "retrieve")
        graph.add_edge("retrieve", "multi_hop")
        graph.add_edge("multi_hop", "generate")
        graph.add_edge("generate", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _condense(self, question: str, history: list[BaseMessage]) -> str:
        """Condense follow-up question using bounded chat history."""
        if not history:
            return question
        chain = CONDENSE_PROMPT | self._llm | StrOutputParser()
        return chain.invoke(
            {"chat_history": _format_history(history), "question": question}
        ).strip()

    def _retrieve(
        self,
        query: str,
        library_filter: Optional[str],
    ) -> list[SearchResult]:
        """Run hybrid or fallback retrieval for *query* and enforce top_k."""
        if settings.hybrid_search_enabled:
            from retrieval.hybrid_retriever import get_hybrid_retriever  # noqa: PLC0415

            retriever = get_hybrid_retriever()
            docs = retriever.retrieve(
                query=query,
                k=self.top_k,
                library_filter=library_filter,
                candidate_k=settings.hybrid_candidate_k,
                rerank=settings.reranker_enabled,
                expand_context=settings.context_expansion_enabled,
            )
            return deduplicate_and_limit(docs, self.top_k)

        if library_filter:
            docs = self._searcher.search_by_library(
                query=query, library=library_filter, k=self.top_k
            )
        else:
            docs = self._searcher.search(query=query, k=self.top_k)
        return deduplicate_and_limit(docs, self.top_k)

    def _run_multi_hop(
        self,
        question: str,
        docs: list[SearchResult],
        library_filter: Optional[str],
    ) -> tuple[list[SearchResult], int]:
        """
        Shared multi-hop helper used by both LangGraph and ``stream_response()``.
        Preserves legitimate multi-hop retrieval while deduplicating and enforcing
        ``self.top_k`` after merging.
        """
        hop_count = 0
        results = deduplicate_and_limit(docs, self.top_k)
        seen_queries = {question.strip().lower()}

        while hop_count < settings.multi_hop_max_hops:
            total_words = sum(len(r.text.split()) for r in results)
            if total_words >= settings.multi_hop_min_words:
                logger.info(
                    "Multi-hop: context sufficient (%d words) – stopping at hop %d.",
                    total_words,
                    hop_count,
                )
                break

            logger.info(
                "Multi-hop: thin context (%d words) – generating sub-query (hop %d/%d).",
                total_words,
                hop_count + 1,
                settings.multi_hop_max_hops,
            )

            db_count = self._searcher.count()
            context_summary = format_context(results, db_count=db_count)[:600]
            try:
                chain = MULTI_HOP_PROMPT | self._llm | StrOutputParser()
                sub_query = chain.invoke(
                    {"question": question, "context_summary": context_summary}
                ).strip()
            except Exception as exc:
                logger.warning("Sub-query generation failed: %s", exc)
                break

            norm_sub = sub_query.strip().lower()
            if not norm_sub or norm_sub in seen_queries:
                logger.info("Multi-hop: empty or duplicate sub-query – stopping.")
                break
            seen_queries.add(norm_sub)
            logger.info("Sub-query: %r", sub_query[:100])

            new_docs = self._retrieve(sub_query, library_filter)
            results = deduplicate_and_limit(results + new_docs, self.top_k)
            hop_count += 1

        return results, hop_count

    def _prepare_generation(
        self,
        question: str,
        docs: list[SearchResult],
        chat_history: list[BaseMessage],
    ) -> dict[str, Any]:
        """
        Filter, deduplicate, cap, and budget-select chunks so displayed sources
        and LLM context match 1-to-1, and log full request token accounting.
        """
        retrieved_count = len(docs)
        trimmed_history = trim_chat_history(chat_history)
        budget = calculate_request_budget(question, trimmed_history)
        min_score = settings.retrieval_min_score
        valid_docs = [d for d in docs if getattr(d, "score", 0.0) >= min_score]

        if not docs or not valid_docs:
            logger.info(
                "Prompt budget | retrieved_chunks=%d | selected_chunks=0 | "
                "estimated_input_tokens=%d | completion_allowance=%d | total_request_tokens=%d",
                retrieved_count,
                budget["system_tokens"] + budget["question_tokens"] + budget["history_tokens"],
                budget["completion_tokens"],
                budget["overhead_tokens"],
            )
            return {
                "no_context": True,
                "selected_docs": [],
                "context": "",
                "trimmed_history": trimmed_history,
                "budget": budget,
            }

        selected_docs = select_chunks_within_budget(
            valid_docs,
            token_budget=budget["effective_context_budget"],
            top_k=self.top_k,
            min_score=min_score,
        )
        db_count = self._searcher.count()
        context = format_context(selected_docs, db_count=db_count)
        context_tokens = count_tokens(context)

        estimated_input_tokens = (
            budget["system_tokens"]
            + budget["question_tokens"]
            + budget["history_tokens"]
            + context_tokens
        )
        completion_allowance = budget["completion_tokens"]
        total_request_tokens = estimated_input_tokens + completion_allowance

        logger.info(
            "Prompt budget | retrieved_chunks=%d | selected_chunks=%d | "
            "context_tokens=%d | estimated_input_tokens=%d | "
            "completion_allowance=%d | total_request_tokens=%d | budget_limit=%d",
            retrieved_count,
            len(selected_docs),
            context_tokens,
            estimated_input_tokens,
            completion_allowance,
            total_request_tokens,
            budget["total_budget"],
        )

        return {
            "no_context": False,
            "selected_docs": selected_docs,
            "context": context,
            "trimmed_history": trimmed_history,
            "budget": budget,
            "estimated_input_tokens": estimated_input_tokens,
            "completion_allowance": completion_allowance,
            "total_request_tokens": total_request_tokens,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_history(messages: list[BaseMessage]) -> str:
    """Convert a list of LangChain messages into a readable string."""
    lines: list[str] = []
    for msg in messages:
        role = "Human" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience function for simple one-shot usage
# ---------------------------------------------------------------------------

def ask(
    question: str,
    chat_history: Optional[list[BaseMessage]] = None,
    library_filter: Optional[str] = None,
) -> RAGResponse:
    """Module-level convenience function to run the RAG pipeline."""
    pipeline = RAGPipeline(library_filter=library_filter)
    return pipeline.ask(question, chat_history=chat_history)
