import argparse
from hashlib import sha256

from sqlalchemy import select, text

from app.config import Settings
from app.documents import TopicChunker, embedding_text, parse_document
from app.logger import configure_logging, get_logger, log_step
from app.models import Embeddings
from app.store import Store, documents, replace_document

logger = get_logger("ingestion")
parsing_logger = get_logger("parsing")
chunking_logger = get_logger("chunking")


def ingest(settings: Settings, force: bool = False) -> None:
    configure_logging()
    files = sorted(settings.documents_dir.glob("*.txt"))
    logger.info("Found %d source files force=%s", len(files), force)
    if not files:
        raise ValueError(f"No TXT files found in {settings.documents_dir}")

    store = Store(settings.database_url)
    try:
        store.initialize()
        embeddings = Embeddings(settings)
        with log_step(logger, "Index transaction"), store.engine.begin() as connection:
            with log_step(logger, "Acquire ingestion lock"):
                connection.execute(text("SELECT pg_advisory_xact_lock(141427, 2)"))
            indexed = dict(connection.execute(select(documents.c.text_file, documents.c.file_hash)).all())
            for path in files:
                with log_step(parsing_logger, "Read and parse source", file=path.name):
                    raw = path.read_bytes()
                    document = parse_document(path, raw.decode("utf-8-sig"), settings.decks_dir)
                digest = sha256(raw + b"\0" + document.source_file.encode()).hexdigest()
                if not force and indexed.get(document.text_file) == digest:
                    logger.info("%s: already indexed", path.name)
                    continue
                tokenizer = embeddings.tokenizer
                with log_step(chunking_logger, "Build topic chunks", file=path.name, passages=len(document.passages)):
                    parts = TopicChunker(tokenizer).build(document)
                chunking_logger.info("%s: prepared %d chunks", path.name, len(parts))
                inputs = [embedding_text(document.project, part.topic, part.content) for part in parts]
                vectors = embeddings.encode(inputs, source=path.name)
                replace_document(connection, document, digest, parts, vectors)
        logger.info("Index committed.")
    finally:
        store.engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the prepared Welspun One TXT files in PostgreSQL.")
    parser.add_argument("--force", action="store_true", help="Re-embed TXT files whose contents did not change.")
    arguments = parser.parse_args()
    ingest(Settings(), arguments.force)


if __name__ == "__main__":
    main()
