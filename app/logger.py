import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

request_id: ContextVar[str] = ContextVar("request_id", default="-")


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


def configure_logging() -> None:
    root = logging.getLogger("welspun_rag")
    root.setLevel(logging.INFO)
    root.propagate = False
    if root.handlers:
        return

    handler = logging.StreamHandler()
    handler.addFilter(RequestContextFilter())
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s [%(name)s] [request=%(request_id)s] %(message)s",
        datefmt="%H:%M:%S",
    ))
    root.addHandler(handler)


def get_logger(stage: str) -> logging.Logger:
    return logging.getLogger(f"welspun_rag.{stage}")


@contextmanager
def log_step(logger: logging.Logger, step: str, **details: object) -> Iterator[None]:
    fields = "".join(f" {name}={value!r}" for name, value in details.items())
    start = perf_counter()
    logger.info("%s started%s", step, fields)
    try:
        yield
    except Exception as exc:
        logger.error("%s failed elapsed_ms=%.1f error=%s%s",
                     step, (perf_counter() - start) * 1000, type(exc).__name__, fields)
        raise
    else:
        logger.info("%s completed elapsed_ms=%.1f%s", step, (perf_counter() - start) * 1000, fields)
