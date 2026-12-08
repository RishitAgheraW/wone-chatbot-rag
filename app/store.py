from collections import defaultdict
from dataclasses import dataclass
from threading import Lock
from uuid import UUID, uuid4

from pgvector.sqlalchemy import VECTOR
from pydantic import SecretStr
from sqlalchemy import (
    ARRAY, JSON, Column, DateTime, ForeignKey, Identity, Integer, MetaData, String,
    Table, Text, UniqueConstraint, Uuid, create_engine, delete, func, inspect, select, text,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import ArgumentError

from app.documents import EMBEDDING_DIMENSIONS, Chunk, Document
from app.logger import get_logger, log_step

logger = get_logger("database")
metadata = MetaData()


def timestamp(name: str) -> Column:
    return Column(name, DateTime(timezone=True), server_default=func.now(), nullable=False)


documents = Table(
    "rag_documents", metadata,
    Column("document_id", Uuid, primary_key=True),
    Column("document_name", Text, nullable=False),
    Column("project_name", String(100), nullable=False),
    Column("source_file", Text, nullable=False),
    Column("text_file", Text, unique=True, nullable=False),
    Column("planning_note", Text, nullable=False),
    Column("file_hash", String(64), nullable=False),
    Column("document_version", Integer, nullable=False),
    timestamp("updated_at"),
)
chunks = Table(
    "rag_chunks", metadata,
    Column("chunk_id", Uuid, primary_key=True),
    Column("document_id", Uuid, ForeignKey("rag_documents.document_id", ondelete="CASCADE"), nullable=False),
    Column("project_name", String(100), nullable=False, index=True),
    Column("topic_name", String(255), nullable=False),
    Column("heading", Text, nullable=False),
    Column("content", Text, nullable=False),
    Column("page_numbers", ARRAY(Integer), nullable=False),
    Column("token_count", Integer, nullable=False),
    Column("embedding", VECTOR(EMBEDDING_DIMENSIONS), nullable=False),
    Column("chunk_index", Integer, nullable=False),
    timestamp("created_at"),
    timestamp("updated_at"),
    UniqueConstraint("document_id", "project_name", "topic_name", "chunk_index"),
)
queries = Table(
    "rag_query_logs", metadata,
    Column("query_id", Uuid, primary_key=True),
    Column("turn_id", Integer, Identity(), unique=True, nullable=False),
    Column("session_id", Uuid, index=True),
    Column("request_type", String(16), server_default="query", nullable=False),
    Column("user_question", Text, nullable=False),
    Column("rewritten_question", Text, nullable=False),
    Column("projects", ARRAY(String(100)), nullable=False),
    Column("retrieved_chunk_ids", ARRAY(Uuid), nullable=False),
    Column("retrieval_scores", JSON, nullable=False),
    Column("generated_answer", Text),
    Column("response_time_ms", Integer, nullable=False),
    timestamp("created_at"),
)


@dataclass(frozen=True)
class Hit:
    chunk_id: UUID
    document_id: UUID
    project: str
    topic: str
    heading: str
    content: str
    pages: list[int]
    chunk_index: int
    title: str
    source_file: str
    planning_note: str
    similarity: float


def upgrade_query_logs(connection) -> None:
    columns = {column["name"]: column for column in inspect(connection).get_columns(queries.name)}
    changes = []
    if "request_type" not in columns:
        changes.append("ADD COLUMN request_type VARCHAR(16) NOT NULL DEFAULT 'query'")
    if not columns["session_id"]["nullable"]:
        changes.append("ALTER COLUMN session_id DROP NOT NULL")
    if not columns["generated_answer"]["nullable"]:
        changes.append("ALTER COLUMN generated_answer DROP NOT NULL")
    if changes:
        connection.execute(text("ALTER TABLE rag_query_logs " + ", ".join(changes)))


class Store:
    def __init__(self, database_url: str | SecretStr):
        url = database_url.get_secret_value() if isinstance(database_url, SecretStr) else database_url
        try:
            self.engine = create_engine(
                url, pool_pre_ping=True, hide_parameters=True,
                connect_args={"connect_timeout": 5, "prepare_threshold": None},
            )
        except (ArgumentError, ValueError):
            raise ValueError("Invalid database connection settings. Check DATABASE_URL or the PostgreSQL settings.") from None
        self._query_logs_ready = False
        self._query_logs_lock = Lock()

    def initialize(self) -> None:
        with log_step(logger, "Initialize pgvector schema"), self.engine.begin() as connection:
            connection.execute(text("SELECT pg_advisory_xact_lock(141427, 1)"))
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            metadata.create_all(connection)
            upgrade_query_logs(connection)
        self._query_logs_ready = True

    def _prepare_query_logs(self) -> None:
        with self._query_logs_lock:
            if self._query_logs_ready:
                return
            with log_step(logger, "Prepare query log schema"), self.engine.begin() as connection:
                # Share the schema lock used by ingestion and other API workers.
                connection.execute(text("SELECT pg_advisory_xact_lock(141427, 1)"))
                queries.create(connection, checkfirst=True)
                upgrade_query_logs(connection)
            self._query_logs_ready = True

    def counts(self) -> tuple[int, int]:
        with self.engine.connect() as connection:
            statement = select(
                select(func.count()).select_from(documents).scalar_subquery(),
                select(func.count()).select_from(chunks).scalar_subquery(),
            )
            return tuple(connection.execute(statement).one())

    def projects(self) -> list[str]:
        with log_step(logger, "Look up indexed projects"), self.engine.connect() as connection:
            return list(connection.scalars(select(documents.c.project_name).distinct().order_by(documents.c.project_name)))

    def search(self, vector, projects: list[str], corporate: bool, limit: int) -> list[Hit]:
        distance = chunks.c.embedding.cosine_distance(vector)
        candidates = select(
            chunks.c.chunk_id, chunks.c.document_id, chunks.c.project_name.label("project"),
            chunks.c.topic_name.label("topic"), chunks.c.heading, chunks.c.content,
            chunks.c.page_numbers.label("pages"), chunks.c.chunk_index,
            documents.c.document_name.label("title"), documents.c.source_file, documents.c.planning_note,
            (1 - distance).label("similarity"),
        ).select_from(chunks.join(documents))
        if corporate:
            candidates = candidates.where(chunks.c.topic_name.startswith("welspun-"))
        elif projects:
            candidates = candidates.where(~chunks.c.topic_name.startswith("welspun-"))
        if projects:
            candidates = candidates.where(chunks.c.project_name.in_(projects))

        order = (distance, chunks.c.chunk_id)
        if len(projects) > 1:
            ranks = func.row_number().over(partition_by=chunks.c.project_name, order_by=order).label("rank")
            ranked = candidates.add_columns(ranks).subquery()
            statement = select(*(column for column in ranked.c if column.key != "rank"))
            statement = statement.where(ranked.c.rank <= limit).order_by(ranked.c.rank, ranked.c.project, ranked.c.chunk_id)
        else:
            statement = candidates.order_by(*order).limit(limit)
        with log_step(logger, "Search pgvector", projects=projects or "all", corporate=corporate,
                      limit=limit), self.engine.connect() as connection:
            hits = [Hit(**row) for row in connection.execute(statement).mappings()]
        logger.info("pgvector returned %d candidates", len(hits))
        return hits

    def record_retrieval(self, **values) -> None:
        self._prepare_query_logs()
        with log_step(logger, "Save retrieval log"), self.engine.begin() as connection:
            connection.execute(queries.insert().values(request_type="retrieve", **values))


def replace_document(connection, document: Document, digest: str, parts: list[Chunk], vectors) -> None:
    statement = insert(documents).values(
        document_id=uuid4(), document_name=document.name, project_name=document.project,
        source_file=document.source_file, text_file=document.text_file, planning_note=document.planning_note,
        file_hash=digest, document_version=1,
    )
    statement = statement.on_conflict_do_update(index_elements=[documents.c.text_file], set_={
        "document_name": statement.excluded.document_name,
        "project_name": statement.excluded.project_name,
        "source_file": statement.excluded.source_file,
        "planning_note": statement.excluded.planning_note,
        "file_hash": statement.excluded.file_hash,
        "document_version": documents.c.document_version + 1,
        "updated_at": func.now(),
    }).returning(documents.c.document_id)
    with log_step(logger, "Write chunks and vectors", file=document.text_file, chunks=len(parts)):
        document_id = connection.scalar(statement)
        connection.execute(delete(chunks).where(chunks.c.document_id == document_id))
        connection.execute(chunks.insert(), [
            dict(chunk_id=uuid4(), document_id=document_id, project_name=document.project,
                 topic_name=part.topic, heading=part.heading, content=part.content, page_numbers=part.pages,
                 token_count=part.token_count, embedding=vector, chunk_index=part.index)
            for part, vector in zip(parts, vectors, strict=True)
        ])
