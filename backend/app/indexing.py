"""
Parse output → chunks → embeddings. Shared by the /upload route and the
evaluation script, so the eval measures exactly the pipeline the app uses.
"""
import asyncio

from app.chunker import chunk_text
from app.embeddings import embed_text
from app.vectorstore import make_chunk_id


def build_chunks(pages: list[dict], source: str, chunk_size: int, overlap: int):
    """Returns (ids, texts, metadatas). chunk_index counts across the whole file."""
    ids, texts, metadatas = [], [], []
    chunk_index = 0
    for page in pages:
        for chunk in chunk_text(page["text"], chunk_size, overlap):
            ids.append(make_chunk_id(source, chunk_index))
            texts.append(chunk)
            metadatas.append({
                "source": source,
                "page": page["page"],
                "chunk_index": chunk_index,
            })
            chunk_index += 1
    return ids, texts, metadatas


async def embed_chunks(texts: list[str], concurrency: int) -> list[list[float]]:
    sem = asyncio.Semaphore(concurrency)

    async def embed_one(text: str):
        async with sem:
            return await embed_text(text)

    return await asyncio.gather(*(embed_one(t) for t in texts))
