"""Ingestion CLI.

    python -m scripts.ingest            # index data/corpus/
    python -m scripts.ingest --reset    # wipe the collection first
    python -m scripts.ingest --stats    # show what's indexed
"""

import argparse
import logging
import sys
import time

from app.config import get_settings
from app.rag.ingest import IngestError, ingest_corpus
from app.rag.store import get_store


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest the document corpus.")
    parser.add_argument("--reset", action="store_true", help="drop the collection first")
    parser.add_argument("--stats", action="store_true", help="show the index and exit")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    store = get_store()

    if args.stats:
        print(f"\ncollection '{settings.collection_name}': {store.count()} chunks")
        for doc in store.list_documents():
            print(f"  {doc.source_file:<32} {doc.chunk_count:>4} chunks  {doc.category}")
        return 0

    if not settings.openai_api_key:
        print("error: OPENAI_API_KEY is not set (copy .env.example to .env)", file=sys.stderr)
        return 1

    print(f"embedding with {settings.embedding_model}")
    start = time.perf_counter()
    try:
        report = ingest_corpus(store, settings, reset=args.reset)
    except IngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"\nindexed {len(report.documents)} documents in {time.perf_counter() - start:.1f}s")
    for doc in report.documents:
        print(
            f"  {doc['source_file']:<32} {doc['chunks']:>4} chunks  "
            f"avg {doc['avg_chunk_chars']:>4} chars  {doc['chunks_with_code']:>3} with code"
        )
    print(f"\ntotal chunks: {store.count()}")
    for skip in report.skipped:
        print(f"  skipped {skip['source']}: {skip['reason']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
