import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

EMBEDDING_DIMENSIONS = 1024
CHUNK_LIMIT = 450
PREFERRED_LIMIT = 400
HEADER = re.compile(r"^\[([^|\n]+) \| (.+?) \| topic=([\w-]+) \| page=(\d+(?:,\s*\d+)*)\]\s*$", re.MULTILINE)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass(frozen=True)
class Passage:
    heading: str
    topic: str
    pages: tuple[int, ...]
    body: str


@dataclass(frozen=True)
class Document:
    project: str
    name: str
    source_file: str
    text_file: str
    planning_note: str
    passages: list[Passage]


@dataclass(frozen=True)
class Chunk:
    topic: str
    index: int
    heading: str
    content: str
    pages: list[int]
    token_count: int


def parse_document(path: Path, text: str, decks_dir: Path) -> Document:
    matches = list(HEADER.finditer(text))
    if not matches:
        raise ValueError(f"{path.name}: no topic headers found")
    metadata = dict(re.findall(r"^([A-Z ]+):[ \t]*(.*)$", text[: matches[0].start()], re.MULTILINE))
    try:
        source = metadata["SOURCE DOCUMENT"].strip()
        name = metadata["DOCUMENT TITLE"].strip()
    except KeyError as exc:
        raise ValueError(f"{path.name}: missing {exc.args[0]} metadata") from exc
    if not (decks_dir / source).is_file():
        # Several prepared text files refer to a duplicate-download filename.
        actual = re.sub(r"\(1\)(?=\.[^.]+$)", "", source)
        if (decks_dir / actual).is_file():
            source = actual

    project = slug(matches[0][1])
    passages = []
    for i, match in enumerate(matches):
        if slug(match[1]) != project:
            raise ValueError(f"{path.name}: mixed project headings")
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if not body or re.search(r"^\[[^\n]*\|\s*topic=", body, re.MULTILINE):
            raise ValueError(f"{path.name}: empty passage or malformed header near {match[2]!r}")
        pages = tuple(int(page) for page in match[4].split(","))
        passages.append(Passage(match[2].strip(), match[3], pages, body))
    return Document(project, name, source, path.name, metadata.get("PLANNING STATUS", ""), passages)


def embedding_text(project: str, topic: str, content: str) -> str:
    return f"Project: {project.replace('-', ' ')}\nTopic: {topic.replace('-', ' ')}\n\n{content}"


class TopicChunker:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))

    def build(self, document: Document) -> list[Chunk]:
        topics: dict[str, list[Passage]] = defaultdict(list)
        for passage in document.passages:
            topics[passage.topic].append(passage)

        chunks = []
        for topic, passages in topics.items():
            group: list[Passage] = []
            index = 1
            for passage in passages:
                for part in self._split(document, passage):
                    candidate = self._make_chunk(document, topic, index, [*group, part])
                    if group and candidate.token_count > PREFERRED_LIMIT:
                        chunks.append(self._make_chunk(document, topic, index, group))
                        index += 1
                        group = []
                    group.append(part)
            if group:
                chunks.append(self._make_chunk(document, topic, index, group))
        return chunks

    def _make_chunk(self, document: Document, topic: str, index: int, parts: list[Passage]) -> Chunk:
        content = "\n\n".join(f"{part.heading}\n{part.body}" for part in parts)
        headings = "\n".join(dict.fromkeys(part.heading for part in parts))
        pages = sorted({page for part in parts for page in part.pages})
        count = self.count(embedding_text(document.project, topic, content))
        return Chunk(topic, index, headings, content, pages, count)

    def _split(self, document: Document, passage: Passage) -> Iterator[Passage]:
        prefix = embedding_text(document.project, passage.topic, passage.heading + "\n")
        if self.count(prefix + passage.body) <= CHUNK_LIMIT:
            yield passage
            return
        if self.count(prefix) >= CHUNK_LIMIT:
            raise ValueError(f"Heading exceeds the embedding budget for {passage.topic}")

        # Keep bullets and table rows intact when they fit. Preserve blank lines within a part.
        lines: list[str] = []
        for line in passage.body.splitlines():
            candidate = "\n".join([*lines, line])
            if self.count(prefix + candidate) <= CHUNK_LIMIT:
                lines.append(line)
                continue
            if lines and (body := "\n".join(lines).strip()):
                yield Passage(passage.heading, passage.topic, passage.pages, body)
            lines = []
            while self.count(prefix + line) > CHUNK_LIMIT:
                index = self._line_split(prefix, line)
                yield Passage(passage.heading, passage.topic, passage.pages, line[:index].strip())
                line = line[index:].lstrip()
            lines.append(line)
        if lines and (body := "\n".join(lines).strip()):
            yield Passage(passage.heading, passage.topic, passage.pages, body)

    def _line_split(self, prefix: str, line: str) -> int:
        offsets = self.tokenizer(line, add_special_tokens=False, return_offsets_mapping=True,
                                 truncation=False, verbose=False)["offset_mapping"]
        budget = CHUNK_LIMIT - self.count(prefix)
        for _, end in reversed(offsets[:budget]):
            if end and self.count(prefix + line[:end]) <= CHUNK_LIMIT:
                return end
        raise ValueError("Cannot fit a content token in the embedding budget")
