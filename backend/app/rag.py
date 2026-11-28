import json
import re
import time

import httpx

from app.config import OLLAMA_BASE_URL, LLM_MODEL, TOP_K
from app.embeddings import embed_text
from app.vectorstore import query as vs_query

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using ONLY the "
    "provided document excerpts. If the excerpts don't contain the answer, "
    "say plainly that the documents don't have enough information — do not "
    "guess. Keep answers concise. Each excerpt is labeled with a number in "
    "square brackets, like [1]. After each claim, cite the excerpt(s) it came "
    "from using those numbers, e.g. [2] or [1][3]. Only cite excerpts you "
    "actually used."
)

NO_CONTEXT_MSG = "I couldn't find anything relevant to that in the uploaded documents."


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


async def retrieve(collection, question: str, top_k: int, source_filter: str | None):
    """Returns (sources, context_blocks, timings_ms). sources[i]['n'] == i + 1 is
    the citation number the model sees for that chunk."""
    timings = {}

    t = time.perf_counter()
    q_embedding = await embed_text(question)
    timings["embed_ms"] = _ms_since(t)

    where = {"source": source_filter} if source_filter else None
    t = time.perf_counter()
    results = vs_query(collection, q_embedding, top_k=top_k, where=where)
    timings["search_ms"] = _ms_since(t)

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    sources, context_blocks = [], []
    for n, (chunk_id, doc, meta, dist) in enumerate(zip(ids, docs, metadatas, distances), start=1):
        sources.append({
            "n": n,
            "chunk_id": chunk_id,
            "source": meta.get("source"),
            "page": meta.get("page"),
            "chunk_index": meta.get("chunk_index"),
            "snippet": doc[:300] + ("…" if len(doc) > 300 else ""),
            # Collection uses cosine distance, so 1 - distance = cosine similarity.
            "relevance": round(1 - dist, 3) if dist is not None else None,
        })
        context_blocks.append(
            f"[{n}] {meta.get('source', 'unknown')} · page {meta.get('page', '?')} "
            f"· chunk {meta.get('chunk_index', '?')}\n{doc}"
        )
    return sources, context_blocks, timings


def extract_citations(answer: str, num_sources: int) -> list[int]:
    """Citation numbers the model actually used, e.g. "...[1][3]" or "[1, 3]" -> [1, 3].
    Numbers outside 1..num_sources (hallucinated citations) are dropped."""
    cited = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for num in group.split(","):
            n = int(num)
            if 1 <= n <= num_sources:
                cited.add(n)
    return sorted(cited)


def _build_prompt(question: str, context_blocks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_blocks)
    return (
        f"Document excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the excerpts above, citing them by number."
    )


def _chat_payload(prompt: str, stream: bool) -> dict:
    return {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": stream,
    }


async def answer_question(
    collection, question: str, top_k: int | None = None, source_filter: str | None = None
) -> dict:
    top_k = top_k or TOP_K
    sources, context_blocks, timings = await retrieve(collection, question, top_k, source_filter)

    if not context_blocks:
        return {"answer": NO_CONTEXT_MSG, "sources": [], "cited": [], "timings_ms": timings}

    prompt = _build_prompt(question, context_blocks)

    t = time.perf_counter()
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=_chat_payload(prompt, False))
        resp.raise_for_status()
        answer = resp.json()["message"]["content"]
    timings["generate_ms"] = _ms_since(t)

    return {
        "answer": answer,
        "sources": sources,
        "cited": extract_citations(answer, len(sources)),
        "timings_ms": timings,
    }


async def stream_answer(
    collection, question: str, top_k: int | None = None, source_filter: str | None = None
):
    """Yields Server-Sent-Events: a 'sources' event, then 'token' events, then 'done'
    (which carries the cited source numbers and per-stage timings)."""
    top_k = top_k or TOP_K
    sources, context_blocks, timings = await retrieve(collection, question, top_k, source_filter)

    yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

    if not context_blocks:
        yield f"data: {json.dumps({'type': 'token', 'content': NO_CONTEXT_MSG})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'cited': [], 'timings_ms': timings})}\n\n"
        return

    prompt = _build_prompt(question, context_blocks)
    answer_parts = []

    t = time.perf_counter()
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "POST", f"{OLLAMA_BASE_URL}/api/chat", json=_chat_payload(prompt, True)
        ) as resp:
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                content = chunk.get("message", {}).get("content", "")
                if content:
                    answer_parts.append(content)
                    yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                if chunk.get("done"):
                    break
    timings["generate_ms"] = _ms_since(t)

    cited = extract_citations("".join(answer_parts), len(sources))
    yield f"data: {json.dumps({'type': 'done', 'cited': cited, 'timings_ms': timings})}\n\n"
