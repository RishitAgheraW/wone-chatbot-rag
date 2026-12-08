from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from time import perf_counter
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from app.documents import slug
from app.logger import configure_logging, get_logger, request_id
from app.models import Embeddings, Reranker, RetrievalModelError
from app.rag import Evidence, Rag, Route, identify_projects
from app.store import Store

logger = get_logger("api")
auth_logger = get_logger("auth")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
Project = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    projects: list[Project] = Field(default_factory=list, max_length=7)
    top_k: int | None = Field(default=None, ge=1, le=8, description="Evidence per project for multi-project requests.")


class Source(BaseModel):
    id: str
    chunk_id: UUID
    document_id: UUID
    project: str
    topic: str
    chunk_index: int
    title: str
    filename: str
    locator_type: Literal["page", "slide"]
    pages: list[int]


class PassageResult(Source):
    heading: str
    content: str
    planning_note: str | None = None
    similarity: float
    rerank_score: float | None


class SearchResult(BaseModel):
    projects: list[str]
    evidence: list[PassageResult]


class Health(BaseModel):
    status: Literal["ready", "not_indexed", "unavailable"]
    documents: int
    chunks: int


def require_key(request: Request, supplied: Annotated[str | None, Security(api_key_header)]) -> None:
    configured = request.app.state.settings.rag_api_key
    if not configured or not configured.get_secret_value():
        auth_logger.warning("API key authentication is unconfigured")
        raise HTTPException(status_code=503, detail="Configure RAG_API_KEY to enable protected endpoints.")
    if not supplied or not compare_digest(supplied.encode(), configured.get_secret_value().encode()):
        auth_logger.warning("API key rejected header_present=%s", bool(supplied))
        raise HTTPException(status_code=401, detail="A valid X-API-Key is required.")
    auth_logger.info("API key accepted")


def get_rag(request: Request) -> Rag:
    return request.app.state.rag


def canonical_projects(requested: list[str], known: list[str]) -> list[str]:
    matches = []
    for project in requested:
        canonical = slug(project)
        resolved = [canonical] if canonical in known else identify_projects(project, known)
        if not resolved:
            raise HTTPException(status_code=422, detail=f"Unknown project {project!r}. See GET /v1/projects.")
        matches.extend(resolved)
    return list(dict.fromkeys(matches))


def source_for(key: str, item: Evidence) -> Source:
    hit = item.hit
    return Source(
        id=key, chunk_id=hit.chunk_id, document_id=hit.document_id, project=hit.project,
        topic=hit.topic, chunk_index=hit.chunk_index, title=hit.title, filename=hit.source_file,
        locator_type="slide" if Path(hit.source_file).suffix.lower() in {".ppt", ".pptx"} else "page",
        pages=hit.pages,
    )


def query_log_fields(question: str, route: Route, results: list[Evidence], start: float) -> dict:
    return {
        "query_id": UUID(request_id.get()),
        "user_question": question,
        "rewritten_question": route.query,
        "projects": route.projects,
        "retrieved_chunk_ids": [item.hit.chunk_id for item in results],
        "retrieval_scores": [
            {"cosine_similarity": item.hit.similarity, "rerank_score": item.rerank_score} for item in results
        ],
        "response_time_ms": round((perf_counter() - start) * 1000),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        configure_logging()
        config = settings or Settings()
        store = Store(config.database_url)
        api.state.settings = config
        reranker = Reranker(config) if config.reranker_enabled else None
        api.state.rag = Rag(store, Embeddings(config), reranker, config)
        logger.info("API started reranking_enabled=%s", config.reranker_enabled)
        try:
            yield
        finally:
            store.engine.dispose()

    api = FastAPI(title="Welspun One RAG API", version="1.0.0", lifespan=lifespan)
    protection = [Depends(require_key)]

    @api.middleware("http")
    async def log_request(request: Request, call_next):
        identifier = uuid4().hex
        token = request_id.set(identifier)
        start = perf_counter()
        logger.info("Request started method=%s path=%r", request.method, request.url.path)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = identifier
            logger.info("Request completed status=%d elapsed_ms=%.1f",
                        response.status_code, (perf_counter() - start) * 1000)
            return response
        except Exception as exc:
            logger.error("Request failed elapsed_ms=%.1f error=%s", (perf_counter() - start) * 1000, type(exc).__name__)
            raise
        finally:
            request_id.reset(token)

    @api.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, error: SQLAlchemyError):
        logger.error("Database operation failed: %s", type(error).__name__)
        return JSONResponse(status_code=503, content={"detail": "RAG database unavailable. Check the database and run ingestion."})

    @api.exception_handler(RetrievalModelError)
    async def retrieval_model_error(request: Request, error: RetrievalModelError):
        logger.error("%s cause=%s", error, type(error.__cause__).__name__)
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @api.get("/health", response_model=Health)
    def health(response: Response, rag: Annotated[Rag, Depends(get_rag)]) -> Health:
        try:
            documents, chunks = rag.store.counts()
        except SQLAlchemyError:
            response.status_code = 503
            return Health(status="unavailable", documents=0, chunks=0)
        if not chunks:
            response.status_code = 503
        return Health(status="ready" if chunks else "not_indexed", documents=documents, chunks=chunks)

    @api.get("/v1/projects", dependencies=protection)
    def projects(rag: Annotated[Rag, Depends(get_rag)]) -> list[str]:
        return rag.store.projects()

    @api.post("/v1/retrieve", dependencies=protection)
    def retrieve(payload: SearchRequest, rag: Annotated[Rag, Depends(get_rag)]) -> SearchResult:
        start = perf_counter()
        known = rag.store.projects()
        if not known:
            raise HTTPException(status_code=503, detail="Index the prepared TXT files before retrieval.")
        route = rag.route(payload.question, canonical_projects(payload.projects, known), known)
        results = rag.retrieve(route, payload.top_k)
        evidence = [PassageResult(
            **source_for(f"S{index}", item).model_dump(), heading=item.hit.heading,
            content=item.hit.content, similarity=item.hit.similarity, rerank_score=item.rerank_score,
            planning_note=(item.hit.planning_note or None) if not item.hit.topic.startswith("welspun-") else None,
        ) for index, item in enumerate(results, 1)]
        rag.store.record_retrieval(**query_log_fields(payload.question, route, results, start))
        return SearchResult(projects=route.projects, evidence=evidence)

    return api


app = create_app()
