"""
Answer-quality evaluation for Ask Your Documents (separate from the retrieval eval).

Three stages, run one at a time from the backend/ folder:

  1. verify  Check the key-point checklist against the reference-answer PDF:
             every source_quote must appear verbatim in its own answer section,
             none may come from a "(not in slides)" line, and each answer has 5–10 points.
               python eval/evaluate_answers.py verify --reference ref.pdf

  2. run     Index ONLY the slides into a dedicated Chroma collection, then answer
             every question with the app's own pipeline (answer_question, Ollama).
             Saves the answer, cited numbers, full retrieved chunks and timings.
               python eval/evaluate_answers.py run --questions q.jsonl --slides slides.pdf --reference ref.pdf

  3. score   Judge each answer: key-point coverage and faithfulness to the
             retrieved chunks, with the evidence for every judgment. Writes
             scored.json and report.md.
               python eval/evaluate_answers.py score

The reference PDF is only ever read by `verify`. `run` takes its path only to
refuse to index it.
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import statistics
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
# Use the eval vector store, never the app's own. Must be set before
# app.vectorstore is imported (it opens the Chroma client at import time).
os.environ.setdefault("CHROMA_PERSIST_DIR", str(BACKEND_DIR / "eval_chroma_db"))

from app.config import (  # noqa: E402
    CHUNK_OVERLAP, CHUNK_SIZE, EMBED_CONCURRENCY, EMBEDDING_MODEL, LLM_MODEL, OLLAMA_BASE_URL, TOP_K,
)
from app.indexing import build_chunks, embed_chunks  # noqa: E402
from app.parser import parse_document  # noqa: E402
from app.rag import answer_question  # noqa: E402
from app.vectorstore import add_chunks, get_collection  # noqa: E402

DATA_DIR = BACKEND_DIR / "eval" / "answer_quality"
COLLECTION = "answer_eval_slides"
EXCLUDE_MARKER = "(not in slides)"

# Judge settings. temperature 0 + fixed seed + one request at a time makes
# Ollama's output repeatable for the same model build and prompt.
JUDGE_OPTIONS = {"temperature": 0, "seed": 42}
PROMPT_VERSION = "v2"


# ---------------------------------------------------------------- helpers

CITATION_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def norm(text: str) -> str:
    """Lowercase letters and digits only, no spaces. Makes quote matching
    immune to PDF extraction quirks (joined words, line breaks, dashes,
    arrows) and to citation markers like [2]."""
    return re.sub(r"[^a-z0-9]", "", CITATION_RE.sub("", text).lower())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_questions(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    items = json.loads(text) if text.startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    for i, q in enumerate(items, start=1):
        if not {"id", "question"} <= q.keys():
            sys.exit(f"Question #{i} needs 'id' (e.g. \"Q1\") and 'question' fields.")
    return items


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------- stage 1: verify

PAGE_FURNITURE_RE = re.compile(r"^\s*(Unit\s*IV\b.*10-Mark Answers|Page \d+ of \d+)\s*$")
SECTION_RE = re.compile(r"^\s*Q(\d{1,2})\.")


def load_reference_sections(path: Path) -> dict[str, list[str]]:
    """Reference PDF text layer, split into {"Q1": [lines], ...}. Running
    headers/footers are dropped so they don't break quotes across pages.
    Images have no text layer, so image-only content never appears here."""
    lines = [
        line
        for page in parse_document(str(path))
        for line in page["text"].splitlines()
        if not PAGE_FURNITURE_RE.match(line)
    ]
    sections: dict[str, list[str]] = {}
    current = None
    for line in lines:
        m = SECTION_RE.match(line)
        if m:
            current = f"Q{int(m.group(1))}"
            sections[current] = []
        if current:
            sections[current].append(line)
    return sections


ANSWERABLE = {"text", "partial"}  # slide_support levels the app can possibly retrieve


def cmd_verify(args):
    sections = load_reference_sections(Path(args.reference))
    kp = load_json(Path(args.keypoints))
    slide_pages = {p["page"]: norm(p["text"]) for p in parse_document(args.slides)} if args.slides else None
    problems = 0
    print(f"Reference sections found: {', '.join(sections) or 'none'}\n")

    for q in kp["questions"]:
        lines = sections.get(q["id"])
        points = q["key_points"]
        header = f"{q['id']} ({len(points)} points)"
        if lines is None:
            print(f"{header}: NO MATCHING SECTION in the reference PDF")
            problems += 1
            continue
        section = norm(" ".join(lines))
        excluded = [norm(line) for line in lines if EXCLUDE_MARKER in line]
        bad = [] if 5 <= len(points) <= 10 else ["  needs 5–10 key points"]
        for p in points:
            quote = norm(p["source_quote"])
            if not quote or quote not in section:
                bad.append(f"  {p['id']}: source_quote not found in {q['id']} — \"{p['source_quote']}\"")
            elif any(_overlap(quote, e) >= min(15, len(quote)) for e in excluded):
                bad.append(f"  {p['id']}: comes from a '{EXCLUDE_MARKER}' line — remove it")
            # The slide quote must be on the named slide's text layer, so
            # "answerable" really means the app can extract it.
            if p.get("slide_support") == "partial" and not p.get("point_slides"):
                bad.append(f"  {p['id']}: partial point needs a trimmed 'point_slides' version")
            if slide_pages is not None and p.get("slide_support") in ANSWERABLE:
                sq, page = norm(p.get("slide_quote") or ""), p.get("slide_page")
                if not sq or sq not in slide_pages.get(page, ""):
                    bad.append(f"  {p['id']}: slide_quote not found on slide {page} — \"{p.get('slide_quote')}\"")
        problems += len(bad)
        print(f"{header}: {'OK' if not bad else f'{len(bad)} problem(s)'}")
        for b in bad:
            print(b)

    print(f"\n{'All key points verified.' if not problems else f'{problems} problem(s) to fix.'}")
    sys.exit(1 if problems else 0)


def _overlap(a: str, b: str) -> int:
    m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size


# ---------------------------------------------------------------- stage 2: run

async def cmd_run(args):
    questions = load_questions(Path(args.questions))
    kp_ids = {q["id"] for q in load_json(Path(args.keypoints))["questions"]}
    missing = [q["id"] for q in questions if q["id"] not in kp_ids]
    if missing:
        sys.exit(f"No key points for question id(s): {missing}")

    # Guard: the reference answers must never reach the vector store.
    reference = Path(args.reference).resolve()
    ref_hash = sha256(reference)
    slides = [Path(s).resolve() for s in args.slides]
    for s in slides:
        if s == reference or sha256(s) == ref_hash:
            sys.exit(f"Refusing to index {s.name}: it is the reference-answer PDF.")

    print(f"Indexing {len(slides)} slide file(s) into a fresh '{COLLECTION}' collection…")
    collection = get_collection(COLLECTION, reset=True)
    for s in slides:
        pages = parse_document(str(s))
        ids, texts, metas = build_chunks(pages, s.name, CHUNK_SIZE, CHUNK_OVERLAP)
        add_chunks(collection, ids, await embed_chunks(texts, EMBED_CONCURRENCY), texts, metas)
        print(f"  {s.name}: {len(texts)} chunks")
    indexed = {m["source"] for m in collection.get(include=["metadatas"])["metadatas"]}
    assert indexed == {s.name for s in slides}, f"unexpected sources in index: {indexed}"

    # Warm-up so model loading doesn't land in the first question's timings.
    await answer_question(collection, "warm-up", args.top_k, None)

    results = []
    for i, q in enumerate(questions, start=1):
        res = await answer_question(collection, q["question"], args.top_k, None)
        # The API only returns 300-char snippets; faithfulness needs full chunk text.
        ids = [s["chunk_id"] for s in res["sources"]]
        got = collection.get(ids=ids, include=["documents"]) if ids else {"ids": [], "documents": []}
        full_text = dict(zip(got["ids"], got["documents"]))
        results.append({
            "id": q["id"],
            "question": q["question"],
            "answer": res["answer"],
            "cited": res["cited"],
            "timings_ms": res["timings_ms"],
            "retrieved": [
                {k: s[k] for k in ("n", "chunk_id", "source", "page", "chunk_index", "relevance")}
                | {"text": full_text.get(s["chunk_id"], "")}
                for s in res["sources"]
            ],
        })
        print(f"  [{i:>2}/{len(questions)}] {q['id']}: {sum(res['timings_ms'].values()) / 1000:.1f}s")

    write_json(Path(args.out), {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "llm_model": LLM_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "chunk_size_chars": CHUNK_SIZE,
            "chunk_overlap_chars": CHUNK_OVERLAP,
            "top_k": args.top_k,
            "slides": [{"file": s.name, "sha256": sha256(s)} for s in slides],
        },
        "results": results,
    })
    print(f"\nSaved answers, retrieved chunks and timings to {args.out}")


# ---------------------------------------------------------------- stage 3: score

# In both schemas the evidence comes BEFORE the verdict: the model generates
# fields in order, so it must find and copy the supporting text first and only
# then decide. (Verdict-first made it commit to "absent" without looking.)
COVERAGE_SYSTEM = (
    "You grade an answer against ONE key point from a marking scheme.\n"
    "Step 1 (evidence): find the sentence in the ANSWER that best matches the key point and "
    "copy it exactly as written. Use an empty string only if nothing in the answer is about it.\n"
    "Step 2 (verdict): 'present' if that sentence states the same fact, even in different "
    "words (e.g. 'divided' = 'split', 'mean' = 'average', 'held out for testing' = 'used for "
    "testing'). Numbers and named items must match. 'absent' if the answer does not state "
    "it, or only states a related but different fact."
)
COVERAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "verdict": {"type": "string", "enum": ["present", "absent"]},
    },
    "required": ["evidence", "verdict"],
}

FAITH_SYSTEM = (
    "You check ONE claim from an answer against numbered source excerpts.\n"
    "Step 1 (excerpt, evidence): find the excerpt text that best supports the claim; give "
    "its number and copy that text exactly as written (number 0 and empty text if none).\n"
    "Step 2 (verdict): 'supported' if every fact in the claim is stated in, or directly "
    "implied by, that text, even in different words. 'unsupported' if any fact is missing "
    "from the excerpts. Do not use outside knowledge: a claim that is true but not in the "
    "excerpts is unsupported."
)
FAITH_SCHEMA = {
    "type": "object",
    "properties": {
        "excerpt": {"type": "integer"},
        "evidence": {"type": "string"},
        "verdict": {"type": "string", "enum": ["supported", "unsupported"]},
    },
    "required": ["excerpt", "evidence", "verdict"],
}

# Statements that the documents lack the information are abstentions, not
# factual claims about the topic, so they are listed but not scored.
ABSTENTION_RE = re.compile(
    r"(do(es)?n[’']t|do(es)? not)\s+(contain|have|provide|include|mention|cover|specify)"
    r"|not enough information|no information",
    re.I,
)


def split_claims(answer: str) -> list[str]:
    """Deterministic claim split: one claim per sentence or list item. Pieces
    with fewer than 4 words (headings, "e.g.") are dropped."""
    text = re.sub(r"\*\*|__|`|#+ ", "", answer)
    claims = []
    for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|\n+", text):
        piece = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", piece).strip()
        if len(re.findall(r"[A-Za-z0-9]+", CITATION_RE.sub("", piece))) >= 4:
            claims.append(piece)
    return claims


async def judge(client, model: str, system: str, user: str, schema: dict) -> dict:
    resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json={
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "format": schema,
        "options": JUDGE_OPTIONS,
    })
    resp.raise_for_status()
    try:
        return json.loads(resp.json()["message"]["content"])
    except (json.JSONDecodeError, KeyError):
        return {"verdict": "judge_error", "evidence": resp.text[:500]}


async def _judge_point(client, model, answer: str, point_text: str) -> dict:
    j = await judge(client, model, COVERAGE_SYSTEM,
                    f"KEY POINT:\n{point_text}\n\nANSWER:\n{answer}", COVERAGE_SCHEMA)
    evidence = (j.get("evidence") or "").strip()
    # The judge's "present" only counts if its quote really is in the answer.
    verified = j.get("verdict") == "present" and len(norm(evidence)) >= 10 and norm(evidence) in norm(answer)
    note = ""
    if j.get("verdict") == "present" and not verified:
        note = "judge said present, but its quote is not in the answer → counted as missed"
    elif j.get("verdict") == "judge_error":
        note = "judge returned invalid JSON → counted as missed"
    return {"judge_verdict": j.get("verdict"), "evidence": evidence, "covered": verified, "note": note}


async def score_coverage(client, model, answer: str, points: list[dict]) -> list[dict]:
    """Every point is judged on its original wording (full-reference score).
    `partial` points are also judged on their trimmed `point_slides` wording,
    which is what the slide-answerable score uses."""
    out = []
    for p in points:
        support = p.get("slide_support", "text")
        row = {"id": p["id"], "point": p["point"], "slide_support": support,
               **await _judge_point(client, model, answer, p["point"])}
        if support == "partial" and p.get("point_slides"):
            row["slides_version"] = {"point": p["point_slides"],
                                     **await _judge_point(client, model, answer, p["point_slides"])}
        # What the slide-answerable score counts for this point (None = not answerable).
        if support == "text":
            row["covered_answerable"] = row["covered"]
        elif support == "partial":
            row["covered_answerable"] = row.get("slides_version", row)["covered"]
        else:
            row["covered_answerable"] = None
        out.append(row)
    return out


async def score_faithfulness(client, model, answer: str, chunks: list[dict]) -> list[dict]:
    excerpts = "\n\n".join(f"[{c['n']}] {c['text']}" for c in chunks)
    by_n = {c["n"]: norm(c["text"]) for c in chunks}
    out = []
    for claim in split_claims(answer):
        if ABSTENTION_RE.search(claim):
            out.append({"claim": claim, "status": "abstention", "excerpt": None, "evidence": "", "note": "not scored"})
            continue
        j = await judge(client, model, FAITH_SYSTEM,
                        f"CLAIM:\n{CITATION_RE.sub('', claim).strip()}\n\nSOURCE EXCERPTS:\n{excerpts}", FAITH_SCHEMA)
        evidence = (j.get("evidence") or "").strip()
        n = j.get("excerpt")
        # "Supported" only counts if the quoted support really is in that excerpt.
        verified = (j.get("verdict") == "supported" and n in by_n
                    and len(norm(evidence)) >= 10 and norm(evidence) in by_n[n])
        note = ""
        if j.get("verdict") == "supported" and not verified:
            note = "judge said supported, but its quote is not in the named excerpt → counted as unsupported"
        elif j.get("verdict") == "judge_error":
            note = "judge returned invalid JSON → counted as unsupported"
        out.append({
            "claim": claim, "status": "supported" if verified else "unsupported",
            "judge_verdict": j.get("verdict"), "excerpt": n, "evidence": evidence, "note": note,
        })
    return out


async def model_digest(client, model: str) -> str | None:
    tags = (await client.get(f"{OLLAMA_BASE_URL}/api/tags")).json().get("models", [])
    name = model if ":" in model else f"{model}:latest"
    return next((m["digest"] for m in tags if m["name"] == name), None)


async def cmd_score(args):
    run = load_json(Path(args.run))
    kp = {q["id"]: q["key_points"] for q in load_json(Path(args.keypoints))["questions"]}
    scored = []
    async with httpx.AsyncClient(timeout=300.0) as client:
        digest = await model_digest(client, args.judge_model)
        if digest is None:
            sys.exit(f"Judge model '{args.judge_model}' is not installed. Run: ollama pull {args.judge_model}")
        for i, r in enumerate(run["results"], start=1):
            coverage = await score_coverage(client, args.judge_model, r["answer"], kp[r["id"]])
            claims = await score_faithfulness(client, args.judge_model, r["answer"], r["retrieved"])
            judged = [c for c in claims if c["status"] != "abstention"]
            cov = sum(c["covered"] for c in coverage) / len(coverage)
            # Coverage of only the points the slides' text can support: the
            # fair measure of the RAG system, since it can't retrieve images
            # or content that isn't in its corpus.
            ans = [c for c in coverage if c["covered_answerable"] is not None]
            cov_ans = sum(c["covered_answerable"] for c in ans) / len(ans) if ans else None
            faith = sum(c["status"] == "supported" for c in judged) / len(judged) if judged else None
            scored.append({
                "id": r["id"], "question": r["question"], "answer": r["answer"],
                "coverage": round(cov, 3),
                "coverage_answerable": round(cov_ans, 3) if cov_ans is not None else None,
                "missed": [c["id"] for c in coverage if not c["covered"]],
                "faithfulness": round(faith, 3) if faith is not None else None,
                "unsupported_claims": sum(c["status"] == "unsupported" for c in judged),
                "coverage_judgments": coverage,
                "faithfulness_judgments": claims,
                "retrieved": [{k: c[k] for k in ("n", "chunk_id", "source", "page")} for c in r["retrieved"]],
                "timings_ms": r["timings_ms"],
            })
            print(f"  [{i:>2}/{len(run['results'])}] {r['id']}: coverage {cov:.0%} "
                  f"(answerable {'n/a' if cov_ans is None else f'{cov_ans:.0%}'}), "
                  f"faithfulness {'n/a' if faith is None else f'{faith:.0%}'}")

    faith_vals = [s["faithfulness"] for s in scored if s["faithfulness"] is not None]
    total_points = sum(len(s["coverage_judgments"]) for s in scored)
    ans_vals = [s["coverage_answerable"] for s in scored if s["coverage_answerable"] is not None]
    all_points = [c for s in scored for c in s["coverage_judgments"]]
    ans_points = [c for c in all_points if c["covered_answerable"] is not None]
    # Coverage per slide_support level, for before/after comparisons (e.g. OCR
    # should move image_only off ~0). partial uses the trimmed wording.
    by_support = {}
    for level in ("text", "partial", "image_only", "not_in_slides"):
        pts = [c for c in all_points if c["slide_support"] == level]
        if pts:
            hits = sum((c["covered_answerable"] if level in ANSWERABLE else c["covered"]) for c in pts)
            by_support[level] = f"{hits}/{len(pts)}"
    summary = {
        "questions": len(scored),
        "mean_coverage": round(statistics.mean(s["coverage"] for s in scored), 3),
        "key_points_covered": f"{sum(len(s['coverage_judgments']) - len(s['missed']) for s in scored)}/{total_points}",
        "mean_coverage_answerable": round(statistics.mean(ans_vals), 3) if ans_vals else None,
        "answerable_points_covered": f"{sum(c['covered_answerable'] for c in ans_points)}/{len(ans_points)}",
        "coverage_by_slide_support": by_support,
        "mean_faithfulness": round(statistics.mean(faith_vals), 3) if faith_vals else None,
        "unsupported_claims_total": sum(s["unsupported_claims"] for s in scored),
        "latency_ms": {
            stage: {"median": round(statistics.median(v), 1), "p95": round(percentile(v, 95), 1)}
            for stage in ("embed_ms", "search_ms", "generate_ms")
            if (v := [s["timings_ms"][stage] for s in scored if stage in s["timings_ms"]])
        },
    }
    meta = run["meta"] | {
        "judge_model": args.judge_model, "judge_model_digest": digest,
        "judge_options": JUDGE_OPTIONS, "prompt_version": PROMPT_VERSION,
        "keypoints_sha256": sha256(Path(args.keypoints)),
    }
    out_dir = Path(args.out_dir)
    write_json(out_dir / "scored.json", {"meta": meta, "summary": summary, "questions": scored})
    (out_dir / "report.md").write_text(render_report(meta, summary, scored), encoding="utf-8")

    print("Coverage by slide support: " + ", ".join(f"{k} {v}" for k, v in by_support.items()))
    print(f"\nMean coverage {summary['mean_coverage']:.0%} ({summary['key_points_covered']} key points; "
          f"slide-answerable only: "
          f"{'n/a' if summary['mean_coverage_answerable'] is None else format(summary['mean_coverage_answerable'], '.0%')}, "
          f"{summary['answerable_points_covered']})"
          f" · mean faithfulness "
          f"{'n/a' if summary['mean_faithfulness'] is None else format(summary['mean_faithfulness'], '.0%')}"
          f" · {summary['unsupported_claims_total']} unsupported claim(s)")
    print(f"Full results with evidence: {out_dir / 'scored.json'} and {out_dir / 'report.md'}")


def render_report(meta, summary, scored) -> str:
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    lines = [
        "# Answer-quality evaluation", "",
        f"Generator `{meta['llm_model']}` · judge `{meta['judge_model']}` "
        f"(digest `{(meta['judge_model_digest'] or '?')[:12]}`, temperature 0, seed 42) · "
        f"top-k {meta['top_k']} · chunks {meta['chunk_size_chars']} chars", "",
        f"**Mean coverage:** {pct(summary['mean_coverage'])} ({summary['key_points_covered']} key points)  ",
        f"**Mean coverage, slide-answerable points only:** {pct(summary['mean_coverage_answerable'])} "
        f"({summary['answerable_points_covered']})  ",
        "**Coverage by slide support:** " + " · ".join(
            f"{k} {v}" for k, v in summary["coverage_by_slide_support"].items()) + "  ",
        f"**Mean faithfulness:** {pct(summary['mean_faithfulness'])} "
        f"({summary['unsupported_claims_total']} unsupported claims)", "",
        "| Question | Coverage | Coverage (answerable) | Missed key points | Faithfulness | Unsupported claims |",
        "|---|---|---|---|---|---|",
    ]
    for s in scored:
        lines.append(f"| {s['id']} | {pct(s['coverage'])} | {pct(s['coverage_answerable'])} "
                     f"| {', '.join(s['missed']) or '—'} | {pct(s['faithfulness'])} | {s['unsupported_claims']} |")
    for s in scored:
        lines += ["", f"## {s['id']}. {s['question']}", "", "**Answer**", "", s["answer"], "",
                  "**Retrieved chunks:** " + ", ".join(f"[{c['n']}] {c['source']} p.{c['page']}" for c in s["retrieved"]),
                  "", "**Key-point coverage**", ""]
        for c in s["coverage_judgments"]:
            mark = "✅" if c["covered"] else "❌"
            ev = f" — evidence: “{c['evidence']}”" if c["evidence"] else ""
            tag = "" if c["slide_support"] in ANSWERABLE else f" _[{c['slide_support']}]_"
            lines.append(f"- {mark} {c['id']}{tag}: {c['point']}{ev}{' — ' + c['note'] if c['note'] else ''}")
            if sv := c.get("slides_version"):
                smark = "✅" if sv["covered"] else "❌"
                sev = f" — evidence: “{sv['evidence']}”" if sv["evidence"] else ""
                lines.append(f"  - {smark} slides version: {sv['point']}{sev}{' — ' + sv['note'] if sv['note'] else ''}")
        lines += ["", "**Faithfulness (claim by claim)**", ""]
        for c in s["faithfulness_judgments"]:
            mark = {"supported": "✅", "unsupported": "❌", "abstention": "➖"}[c["status"]]
            ev = f" — excerpt [{c['excerpt']}]: “{c['evidence']}”" if c["evidence"] else ""
            lines.append(f"- {mark} {c['claim']}{ev}{' — ' + c['note'] if c['note'] else ''}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI

def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    kp_default = str(DATA_DIR / "keypoints.json")

    v = sub.add_parser("verify", help="check key points against the reference PDF")
    v.add_argument("--reference", required=True)
    v.add_argument("--keypoints", default=kp_default)
    v.add_argument("--slides", help="slides PDF: also check each slide_quote is on its slide_page")

    r = sub.add_parser("run", help="answer every question with the app pipeline")
    r.add_argument("--questions", required=True)
    r.add_argument("--slides", required=True, nargs="+", help="slide files to index (and nothing else)")
    r.add_argument("--reference", required=True, help="only used to refuse indexing it")
    r.add_argument("--keypoints", default=kp_default)
    r.add_argument("--top-k", type=int, default=TOP_K)
    r.add_argument("--out", default=str(DATA_DIR / "results" / "run.json"))

    s = sub.add_parser("score", help="judge coverage and faithfulness, write the report")
    s.add_argument("--run", default=str(DATA_DIR / "results" / "run.json"))
    s.add_argument("--keypoints", default=kp_default)
    s.add_argument("--out-dir", default=str(DATA_DIR / "results"))

    args = p.parse_args()
    args.judge_model = LLM_MODEL  # the judge is always the app's own model (qwen2.5)
    if args.cmd == "verify":
        cmd_verify(args)
    else:
        asyncio.run(cmd_run(args) if args.cmd == "run" else cmd_score(args))


if __name__ == "__main__":
    main()
