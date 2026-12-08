from threading import Lock

from app.config import Settings
from app.documents import CHUNK_LIMIT, EMBEDDING_DIMENSIONS
from app.logger import get_logger, log_step

embedding_logger = get_logger("embedding")
reranking_logger = get_logger("reranking")


class RetrievalModelError(Exception):
    pass


class Embeddings:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._lock = Lock()

    def _load(self):
        if self._model is None:
            model_name = self.settings.embedding_model
            with log_step(embedding_logger, "Load embedding model", model=model_name,
                          device=self.settings.embedding_device or "auto"):
                try:
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer(model_name, device=self.settings.embedding_device)
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    raise RetrievalModelError(f"Could not load {model_name}") from exc
                dimension = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
                if dimension() != EMBEDDING_DIMENSIONS or model.max_seq_length < CHUNK_LIMIT:
                    raise RetrievalModelError("The embedding model does not match the index configuration")
                self._model = model
        return self._model

    @property
    def tokenizer(self):
        with self._lock:
            return self._load().tokenizer

    def encode(self, texts: list[str], *, source: str = "documents"):
        with log_step(embedding_logger, "Generate embeddings", source=source, inputs=len(texts),
                      batch_size=self.settings.embedding_batch_size), self._lock:
            return self._load().encode(texts, batch_size=self.settings.embedding_batch_size,
                                       normalize_embeddings=True, show_progress_bar=False)

    def query(self, question: str):
        prefix = self.settings.embedding_query_prefix.strip()
        text = f"{prefix} {question}" if prefix else question
        return self.encode([text], source="query")[0]


class Reranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._lock = Lock()

    def score(self, question: str, passages: list[str]):
        with log_step(reranking_logger, "Score passages", candidates=len(passages)), self._lock:
            if self._model is None:
                model_name = self.settings.reranker_model
                with log_step(reranking_logger, "Load reranker model", model=model_name,
                              device=self.settings.reranker_device or "auto"):
                    try:
                        from sentence_transformers import CrossEncoder

                        self._model = CrossEncoder(model_name, max_length=self.settings.reranker_max_length,
                                                   device=self.settings.reranker_device)
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        raise RetrievalModelError(f"Could not load {model_name}") from exc
            return self._model.predict([(question, passage) for passage in passages],
                                       batch_size=self.settings.reranker_batch_size, show_progress_bar=False)
