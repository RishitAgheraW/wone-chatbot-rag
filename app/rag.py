import re
from collections import Counter
from dataclasses import dataclass

from app.config import Settings
from app.documents import embedding_text, slug
from app.logger import get_logger
from app.models import Embeddings, Reranker
from app.store import Hit, Store

routing_logger = get_logger("routing")
retrieval_logger = get_logger("retrieval")

ALIASES = {
    "bilaspur-tauru": ("bilaspur", "tauru"),
    "chinnambedu": ("chinnemb edu", "chinnembadu"),
    "cuttack": ("choudwar",),
    "devanahalli": ("north bengaluru", "north bangalore"),
    "hailey-mandi": ("hailley mandi",),
    "hoskote": ("malur",),
}
REGIONS = {
    "bengaluru": ("devanahalli", "hoskote"), "bangalore": ("devanahalli", "hoskote"),
    "ncr": ("bilaspur-tauru", "hailey-mandi"), "gurgaon": ("bilaspur-tauru", "hailey-mandi"),
    "gurugram": ("bilaspur-tauru", "hailey-mandi"),
    "pune": ("talegaon",), "chennai": ("chinnambedu",), "odisha": ("cuttack",),
}
PORTFOLIO = re.compile(
    r"\b(?:all|every|each)\b.{0,35}\b(?:projects?|parks?|sites?)\b|"
    r"\b(?:which|what)\s+(?:welspun(?: one)?\s+)?(?:of (?:the |our )?)?(?:projects?|parks?|sites?)\b|"
    r"\b(?:largest|smallest|highest|tallest|lowest|biggest)\b.*\b(?:warehouse|park|project|site|height)\b|"
    r"\b(?:portfolio[- ]wide|across the portfolio|across (?:all|the) parks)\b", re.I,
)
CORPORATE = re.compile(
    r"\b(?:welspun world|pulse|gateway|property categories|corporate overview|company overview|"
    r"what (?:is|does) welspun one\b|about welspun one\b|welspun one['’]s (?:portfolio|awards|clients))\b", re.I,
)
@dataclass(frozen=True)
class Evidence:
    hit: Hit
    rerank_score: float | None


@dataclass(frozen=True)
class Route:
    query: str
    projects: list[str]
    corporate: bool


def identify_projects(question: str, known: list[str], regions: bool = True) -> list[str]:
    normalized = f"-{slug(question)}-"
    explicit = [project for project in known if any(
        f"-{slug(alias)}-" in normalized for alias in (project, *ALIASES.get(project, ()))
    )]
    if explicit or not regions:
        return explicit
    return [project for project in known if any(
        f"-{region}-" in normalized and project in matches for region, matches in REGIONS.items()
    )]


class Rag:
    def __init__(self, store: Store, embeddings: Embeddings, reranker: Reranker | None, settings: Settings):
        self.store = store
        self.embeddings = embeddings
        self.reranker = reranker
        self.settings = settings

    def route(self, question: str, projects: list[str], known: list[str]) -> Route:
        query = question
        selected = projects or identify_projects(question, known, regions=False)
        corporate = not selected and bool(CORPORATE.search(question))
        if not selected and not corporate:
            selected = identify_projects(question, known)
            if PORTFOLIO.search(question) and not selected:
                selected = known
        if selected and set(identify_projects(query, known)) != set(selected):
            query = f"{query}\nProjects: {', '.join(selected)}"
        routing_logger.info("Resolved search scope projects=%s corporate=%s", selected or "all", corporate)
        return Route(query, selected, corporate)

    def retrieve(self, route: Route, top_k: int | None = None) -> list[Evidence]:
        comparison = len(route.projects) > 1
        if comparison:
            top_k = top_k or self.settings.comparison_top_k
            count = max(top_k, self.settings.comparison_min_candidates)
        else:
            top_k = top_k or self.settings.retrieval_top_k
            count = max(top_k * 2, self.settings.retrieval_min_candidates)
        retrieval_logger.info("Retrieve passages top_k=%d candidate_limit=%d", top_k, count)
        vector = self.embeddings.query(route.query)
        hits = self.store.search(vector, route.projects, route.corporate, count)
        if not hits:
            retrieval_logger.info("Selected 0 passages")
            return []
        if self.reranker is None:
            retrieval_logger.info("Reranking disabled. Using pgvector similarity order.")
            ranked = [Evidence(hit, None) for hit in hits]
        else:
            inputs = [embedding_text(hit.project, hit.topic, hit.content) for hit in hits]
            scores = self.reranker.score(route.query, inputs)
            ranked = [Evidence(hit, float(score)) for hit, score in
                      sorted(zip(hits, scores, strict=True), key=lambda result: float(result[1]), reverse=True)]
        # Keep evidence from every requested project, even when one project dominates the rankings.
        if comparison:
            counts: Counter[str] = Counter()
            results = []
            for item in ranked:
                project = item.hit.project
                if counts[project] < top_k:
                    results.append(item)
                    counts[project] += 1
        else:
            results = ranked[:top_k]
        retrieval_logger.info("Selected %d of %d candidate passages", len(results), len(hits))
        return results

