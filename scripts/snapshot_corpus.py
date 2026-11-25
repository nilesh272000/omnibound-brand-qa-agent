"""Optional fallback: fetch the corpus URLs once and save their text locally.

Some sites block scrapers or change layout. Run this once before recording; it
writes data/acme_corpus_text.json, which sends the same pages as raw `text`
(source = original URL), so the demo doesn't depend on live websites.

    python scripts/snapshot_corpus.py
"""

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from app.errors import DocumentFetchError  # noqa: E402
from app.ingestion import USER_AGENT, fetch_url  # noqa: E402


async def main() -> None:
    corpus = json.loads((ROOT / "data" / "acme_corpus.json").read_text())["documents"]
    out_docs = []
    async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for doc in corpus:
            try:
                text, _ = await fetch_url(client, doc["url"], min_chars=200)
            except DocumentFetchError as exc:
                print(f"SKIP  {exc.message}")
                continue
            out_docs.append({"text": text, "source": doc["url"], "brand": doc["brand"]})
            print(f"OK    {len(text):>6} chars  {doc['url']}")
    dest = ROOT / "data" / "acme_corpus_text.json"
    dest.write_text(json.dumps({"documents": out_docs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(out_docs)} documents to {dest}")


if __name__ == "__main__":
    asyncio.run(main())
