"""LangChain adapters: a document loader, and a vision model built on any chat model.

Needs langchain-core:  pip install "pdf-guru[langchain]"

    from pdf_guru.integrations.langchain import PDFGuruLoader, LangChainVisionModel

    docs = PDFGuruLoader("paper.pdf").load()       # one Document per page

    engine = build_engine(GuruConfig(vision_model=LangChainVisionModel(chat_model)))
    docs = PDFGuruLoader("paper.pdf", engine=engine).load()
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from .. import get_engine
from ..engine import PDFEngine


class PDFGuruLoader(BaseLoader):
    """Load a PDF file as one Document per page.

    Args:
        file_path: the PDF on disk.
        metadata: optional extra metadata copied into every Document, e.g.
            {"origin": "online", "link": "https://..."}. "link", if given, is used as
            the source for provenance and logs. The loader's own keys (source,
            file_path, page, total_pages, title, author, parser) take precedence
            over keys with the same name in metadata.
        engine: the engine to parse with (default: pdf_guru.get_engine(), shared).

    Each Document's metadata: source, file_path, page (0-based), total_pages,
    title, author, and parser (the backend that read the page).
    """

    def __init__(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        engine: PDFEngine | None = None,
    ):
        self.file_path = str(file_path)
        self.metadata = dict(metadata or {})
        self.engine = engine

    def lazy_load(self) -> Iterator[Document]:
        pdf = Path(self.file_path).read_bytes()
        parsed = (self.engine or get_engine()).parse(pdf, source=self.metadata.get("link", self.file_path))

        shared = {
            **self.metadata,
            "source": self.file_path,
            "file_path": self.file_path,
            "total_pages": parsed.info.page_count,
            "title": parsed.info.title,
            "author": parsed.info.author,
        }
        for page in parsed.pages:
            yield Document(page_content=page.content, metadata={**shared, "page": page.index, "parser": page.backend})


class LangChainVisionModel:
    """A pdf-guru vision model on top of a LangChain chat model that accepts images.

    Set the timeout and retries on the chat model itself: pdf-guru stops waiting after
    the vision timeout, but cannot cancel a call in flight.
    """

    def __init__(self, chat_model: Any):
        self.chat_model = chat_model

    def __call__(self, png: bytes, prompt: str) -> str:
        image_url = "data:image/png;base64," + base64.b64encode(png).decode()
        message = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}},
        ])
        return _text_of(self.chat_model.invoke([message]).content)


def _text_of(content) -> str:
    """A chat reply's text: a string, or a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


__all__ = ["LangChainVisionModel", "PDFGuruLoader"]
