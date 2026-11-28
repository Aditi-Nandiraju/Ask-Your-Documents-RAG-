"""
Retrieval + latency evaluation for Ask Your Documents.

For each chunk-size config (default: 300 and 800 tokens) this script:
  1. Indexes the eval documents into its own Chroma collection, using the same
     parse -> chunk -> embed pipeline as /upload.
  2. Finds the "gold" chunk(s) for each question: the chunk(s) of the named
     document that contain the answer passage.
  3. Runs every question through the real answer pipeline and records
     - hit@5: is a gold chunk among the top 5 retrieved?  (also hit@1 and MRR)
     - per-stage time: query embedding, Chroma search, LLM generation
  4. Prints a comparison table and writes per-question details to eval/results/.

Run from the backend/ folder:
    python eval/evaluate.py --questions eval/questions.jsonl --docs-dir uploads

Questions file: JSONL (one object per line) or a JSON array, each with
    {"question": "...", "document": "<file name in docs-dir>", "passage": "<text that contains the answer>"}
"""
import argparse
import asyncio
import difflib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
# Keep eval indexes out of the app's own vector store. Must be set before
# app.vectorstore is imported, because that module opens the Chroma client.
os.environ.setdefault("CHROMA_PERSIST_DIR", str(BACKEND_DIR / "eval_chroma_db"))

from app.config import EMBED_CONCURRENCY, EMBEDDING_MODEL, OLLAMA_BASE_URL  # noqa: E402
from app.indexing import build_chunks, embed_chunks  # noqa: E402
from app.parser import parse_document  # noqa: E402
from app.rag import answer_question, retrieve  # noqa: E402
from app.vectorstore import add_chunks, get_collection  # noqa: E402

# The chunker measures length in characters, so token targets are converted
# using a characters-per-token ratio measured on the eval documents with the
# embedding model's own tokenizer. This is only the fallback if that fails
# (~4 is the usual rule of thumb for English prose; PDFs often run higher).
FALLBACK_CHARS_PER_TOKEN = 4.0
STAGES = ["embed_ms", "search_ms", "generate_ms", "total_ms"]


# ---------- loading ----------

def load_questions(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        items = json.loads(text)
    else:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    for i, q in enumerate(items):
        missing = {"question", "document", "passage"} - q.keys()
        if missing:
            raise ValueError(f"Question #{i + 1} is missing fields: {sorted(missing)}")
    return items


# ---------- gold-chunk matching ----------

def _words(text: str) -> list[str]:
    # Lowercase, letters/digits only: PDF extraction changes line breaks,
    # hyphenation and punctuation, so compare on words, not raw characters.
    return re.findall(r"[a-z0-9]+", text.lower())


def passage_coverage(passage_words: list[str], chunk_text: str) -> float:
    """Fraction of the passage found as one contiguous run of words in the chunk."""
    chunk_words = _words(chunk_text)
    if not passage_words or not chunk_words:
        return 0.0
    m = difflib.SequenceMatcher(None, passage_words, chunk_words, autojunk=False)
    match = m.find_longest_match(0, len(passage_words), 0, len(chunk_words))
    return match.size / len(passage_words)


def find_gold_chunks(question: dict, chunks_by_doc: dict, min_coverage: float) -> list[str]:
    """A chunk is gold if it holds at least `min_coverage` of the answer passage.
    Using a fraction (not "contains all of it") means a passage split across a
    chunk boundary still has a gold chunk: one side holds at least half."""
    passage_words = _words(question["passage"])
    return [
        chunk_id
        for chunk_id, text in chunks_by_doc.get(question["document"], [])
        if passage_coverage(passage_words, text) >= min_coverage
    ]


# ---------- stats ----------

def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile (same as numpy's default)."""
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def count_tokens(texts: list[str]) -> int | None:
    """Total tokens in `texts` according to the embedding model's own tokenizer
    (Ollama's /api/embed reports prompt_eval_count for the batch)."""
    if not texts:
        return None
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            resp = await client.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json={"model": EMBEDDING_MODEL, "input": texts},
            )
            resp.raise_for_status()
            return resp.json()["prompt_eval_count"]
    except (httpx.HTTPError, KeyError):
        return None


def _spread_sample(items: list, n: int) -> list:
    """Every k-th item, so the sample covers all documents, not just the first."""
    step = max(1, len(items) // n)
    return items[::step][:n]


async def measure_chars_per_token(pages_by_doc: dict) -> float:
    # 2000-char pieces stay well under the embedding model's context window,
    # so nothing gets truncated (truncation would undercount tokens).
    pieces = [
        page["text"][i:i + 2000]
        for pages in pages_by_doc.values()
        for page in pages
        for i in range(0, len(page["text"]), 2000)
    ]
    pieces = _spread_sample(pieces, 400)
    tokens = await count_tokens(pieces)
    if not tokens:
        print(f"  (could not measure tokens; assuming {FALLBACK_CHARS_PER_TOKEN} chars/token)")
        return FALLBACK_CHARS_PER_TOKEN
    return sum(len(p) for p in pieces) / tokens


# ---------- one config ----------

async def run_config(tokens: int, chars_per_token: float, args, questions: list[dict],
                     pages_by_doc: dict) -> dict:
    chunk_chars = round(tokens * chars_per_token)
    overlap_chars = int(chunk_chars * args.overlap)
    print(f"\n=== {tokens}-token chunks ({chunk_chars} chars, {overlap_chars} overlap) ===")

    collection = get_collection(f"eval_{tokens}tok", reset=True)
    chunks_by_doc: dict[str, list[tuple[str, str]]] = {}
    all_texts: list[str] = []
    whole_page_chunks = 0

    t = time.perf_counter()
    for doc, pages in pages_by_doc.items():
        ids, texts, metas = build_chunks(pages, doc, chunk_chars, overlap_chars)
        embeddings = await embed_chunks(texts, EMBED_CONCURRENCY)
        add_chunks(collection, ids, embeddings, texts, metas)
        chunks_by_doc[doc] = list(zip(ids, texts))
        all_texts.extend(texts)
        # The app chunks each page separately, so a page shorter than the chunk
        # size becomes one (smaller) chunk. Count these: if most chunks are
        # whole pages, raising the chunk size further changes nothing.
        page_counts: dict[int, int] = {}
        for m in metas:
            page_counts[m["page"]] = page_counts.get(m["page"], 0) + 1
        whole_page_chunks += sum(1 for c in page_counts.values() if c == 1)
        print(f"  indexed {doc}: {len(texts)} chunks")
    index_s = time.perf_counter() - t

    sample = _spread_sample(all_texts, 100)
    sample_tokens = await count_tokens(sample)
    mean_tokens = sample_tokens / len(sample) if sample_tokens else None

    # Warm-up: the first Ollama call for a model includes loading it into
    # memory, which would otherwise show up as a huge outlier in p95.
    await (answer_question if args.llm else retrieve)(collection, "warm-up question", args.top_k, None)

    rows = []
    for i, q in enumerate(questions, start=1):
        gold = find_gold_chunks(q, chunks_by_doc, args.min_coverage)
        if args.llm:
            result = await answer_question(collection, q["question"], args.top_k, None)
            sources, timings = result["sources"], result["timings_ms"]
            answer, cited = result["answer"], result["cited"]
        else:
            sources, _, timings = await retrieve(collection, q["question"], args.top_k, None)
            answer, cited = None, None
        timings["total_ms"] = round(sum(timings.values()), 1)

        retrieved = [s["chunk_id"] for s in sources]
        rank = next((r for r, cid in enumerate(retrieved, start=1) if cid in gold), None)
        rows.append({
            "question": q["question"],
            "document": q["document"],
            "gold_chunks": gold,
            "retrieved": retrieved,
            "rank": rank,
            "hit": rank is not None,
            "passage_found": bool(gold),
            "timings_ms": timings,
            "answer": answer,
            "cited": cited,
        })
        status = "no gold chunk!" if not gold else (f"hit @ {rank}" if rank else "miss")
        print(f"  [{i:>2}/{len(questions)}] {status:<15} {q['question'][:70]}")

    scored = [r for r in rows if r["passage_found"]]
    n = len(scored)
    summary = {
        "target_tokens": tokens,
        "chunk_chars": chunk_chars,
        "overlap_chars": overlap_chars,
        "num_chunks": len(all_texts),
        "mean_tokens_per_chunk": round(mean_tokens, 1) if mean_tokens else None,
        "whole_page_chunk_pct": round(100 * whole_page_chunks / len(all_texts), 1) if all_texts else None,
        "index_seconds": round(index_s, 1),
        "questions_scored": n,
        "questions_unmatched": len(rows) - n,
        "hit_at_k": round(sum(r["hit"] for r in scored) / n, 3) if n else None,
        "hit_at_1": round(sum(r["rank"] == 1 for r in scored) / n, 3) if n else None,
        "mrr": round(sum(1 / r["rank"] for r in scored if r["rank"]) / n, 3) if n else None,
        "latency_ms": {},
    }
    for stage in STAGES:
        vals = [r["timings_ms"][stage] for r in rows if stage in r["timings_ms"]]
        if vals:
            summary["latency_ms"][stage] = {
                "median": round(statistics.median(vals), 1),
                "p95": round(percentile(vals, 95), 1),
            }
    return {"summary": summary, "questions": rows}


# ---------- report ----------

def print_report(results: list[dict], top_k: int):
    s = [r["summary"] for r in results]
    col = lambda vals: "".join(f"{str(v):>16}" for v in vals)  # noqa: E731

    print("\n" + "=" * (28 + 16 * len(s)))
    print(f"{'':<28}" + col(f"{x['target_tokens']} tokens" for x in s))
    print(f"{'chunks indexed':<28}" + col(x["num_chunks"] for x in s))
    print(f"{'measured tokens/chunk':<28}" + col(x["mean_tokens_per_chunk"] for x in s))
    print(f"{'% chunks = whole page':<28}" + col(x["whole_page_chunk_pct"] for x in s))
    print(f"{'questions scored':<28}" + col(x["questions_scored"] for x in s))
    print(f"{f'hit rate @{top_k}':<28}" + col(x["hit_at_k"] for x in s))
    print(f"{'hit rate @1':<28}" + col(x["hit_at_1"] for x in s))
    print(f"{'MRR':<28}" + col(x["mrr"] for x in s))
    for stage in STAGES:
        if all(stage in x["latency_ms"] for x in s):
            print(f"{stage + ' median / p95':<28}" + col(
                f"{x['latency_ms'][stage]['median']} / {x['latency_ms'][stage]['p95']}" for x in s
            ))
    print("=" * (28 + 16 * len(s)))

    unmatched = {q["question"] for r in results for q in r["questions"] if not q["passage_found"]}
    if unmatched:
        print(f"\n{len(unmatched)} question(s) were left out of the hit rate because no chunk "
              "contains their passage (check the passage text matches the document):")
        for q in sorted(unmatched):
            print(f"  - {q}")


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("--docs-dir", default=str(BACKEND_DIR / "uploads"))
    p.add_argument("--chunk-tokens", type=int, nargs="+", default=[300, 800])
    p.add_argument("--overlap", type=float, default=0.15, help="overlap as a fraction of chunk size")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--min-coverage", type=float, default=0.5,
                   help="fraction of the passage a chunk must contain to count as the correct chunk")
    p.add_argument("--no-llm", dest="llm", action="store_false",
                   help="retrieval only: skip LLM generation (much faster, no generate_ms)")
    p.add_argument("--out", type=Path, default=BACKEND_DIR / "eval" / "results")
    args = p.parse_args()

    questions = load_questions(args.questions)
    docs = sorted({q["document"] for q in questions})
    missing = [d for d in docs if not (Path(args.docs_dir) / d).exists()]
    if missing:
        sys.exit(f"Documents not found in {args.docs_dir}: {missing}")
    print(f"{len(questions)} questions over {len(docs)} documents")

    pages_by_doc = {d: parse_document(str(Path(args.docs_dir) / d)) for d in docs}
    chars_per_token = await measure_chars_per_token(pages_by_doc)
    print(f"Measured {chars_per_token:.2f} characters per token ({EMBEDDING_MODEL} tokenizer)")

    results = [await run_config(t, chars_per_token, args, questions, pages_by_doc)
               for t in args.chunk_tokens]
    print_report(results, args.top_k)

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPer-question details: {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
