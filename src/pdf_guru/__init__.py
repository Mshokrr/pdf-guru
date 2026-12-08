"""pdf-guru: page-by-page PDF parsing, each page read by the cheapest backend that can handle it.

    import pdf_guru

    parsed = pdf_guru.parse("paper.pdf")          # path or raw bytes
    print(parsed.markdown)                          # every page, in order
    for page in parsed.pages:
        print(page.index, page.backend, len(page.content))

For control over which backends run and how, build an engine from a GuruConfig:

    engine = pdf_guru.build_engine(pdf_guru.GuruConfig(backends=frozenset({"text", "table", "ocr"})))
    parsed = engine.parse(pdf_bytes, source="https://example.com/paper.pdf")
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from functools import cache
from pathlib import Path

from .backends import DoclingBackend, OcrBackend, PageBackend, TableBackend, TextBackend, VisionBackend
from .backends.availability import AVAILABLE, Availability, require_packages, unavailable
from .config import BACKEND_NAMES, GuruConfig, VisionModel
from .engine import PDFEngine
from .models import DocumentInfo, PageClassification, PageFeatures, PageResult, PageType, ParsedPDF
from .page_classifier import PageClassifier, Thresholds
from .registry import BackendRegistry

__version__ = "0.1.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())  # a library logs; the application decides where to

# Every built-in backend, by name. The registry drops the ones that cannot run here
# (optional dependency not installed, models not downloaded, no vision model given)
# and builds each page type's ladder from what the rest declare (cost, handles).
BACKENDS: dict[str, type] = {
    "text": TextBackend,
    "table": TableBackend,
    "ocr": OcrBackend,
    "docling": DoclingBackend,
    "vision": VisionBackend,  # handles every page type, so it comes last on every ladder
}


def build_backends(config: GuruConfig) -> list[PageBackend]:
    """The built-in backends the config allows, each set up from it."""
    factories = {
        "text": lambda: TextBackend(),
        "table": lambda: TableBackend(),
        "ocr": lambda: OcrBackend(dpi=config.ocr_dpi, min_score=config.ocr_min_score),
        "docling": lambda: DoclingBackend(formulas=config.docling_formulas, models_path=config.docling_models_path),
        "vision": lambda: VisionBackend(
            config.vision_model,
            dpi=config.vision_dpi,
            timeout=config.vision_timeout,
            page_limit=config.vision_page_limit,
            max_workers=config.vision_max_workers,
        ),
    }
    return [factories[name]() for name in BACKEND_NAMES if config.allows(name)]


def build_engine(
    config: GuruConfig | None = None,
    *,
    extra_backends: Iterable[PageBackend] = (),
    classifier: PageClassifier | None = None,
) -> PDFEngine:
    """A new engine. Build one per application and reuse it: it owns the worker pools,
    and each backend's availability is checked once, here.

    extra_backends: your own PageBackend implementations, placed on the ladders by
    their `cost` and `handles` alongside the built-in ones.
    """
    config = config or GuruConfig()
    return PDFEngine(
        classifier=classifier or PageClassifier(),
        registry=BackendRegistry([*build_backends(config), *extra_backends]),
    )


@cache
def get_engine() -> PDFEngine:
    """The shared default engine, configured from the environment (GuruConfig.from_env()).

    Built once per process. Vision stays off (no model in the environment). To change
    the settings, build your own engine with build_engine(), or call
    get_engine.cache_clear() after changing the environment.
    """
    return build_engine(GuruConfig.from_env())


def parse(pdf: bytes | str | Path, source: str | None = None, *, engine: PDFEngine | None = None) -> ParsedPDF:
    """Parse a PDF given as raw bytes or a path. `source` (URL or path) is kept for provenance and logs."""
    if isinstance(pdf, (str, Path)):
        source = source or str(pdf)
        pdf = Path(pdf).expanduser().read_bytes()
    return (engine or get_engine()).parse(pdf, source=source or "<bytes>")


__all__ = [
    "AVAILABLE",
    "Availability",
    "BACKENDS",
    "BACKEND_NAMES",
    "BackendRegistry",
    "DocumentInfo",
    "DoclingBackend",
    "GuruConfig",
    "OcrBackend",
    "PDFEngine",
    "PageBackend",
    "PageClassification",
    "PageClassifier",
    "PageFeatures",
    "PageResult",
    "PageType",
    "ParsedPDF",
    "TableBackend",
    "TextBackend",
    "Thresholds",
    "VisionBackend",
    "VisionModel",
    "__version__",
    "build_backends",
    "build_engine",
    "get_engine",
    "parse",
    "require_packages",
    "unavailable",
]
