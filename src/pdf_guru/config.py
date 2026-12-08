"""Everything the engine can be told, in one object you pass in.

pdf-guru never reaches into a host application for settings or credentials: the
host builds a GuruConfig (in code, or from environment variables with from_env())
and hands it to build_engine(). The one thing it cannot build itself is a vision
model, because that needs your provider, model name and API key: you inject it as
`vision_model`, any callable that takes a PNG and a prompt and returns text (see
pdf_guru.integrations.langchain.LangChainVisionModel for a ready-made adapter).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Protocol

logger = logging.getLogger(__name__)

BACKEND_NAMES = ("text", "table", "ocr", "docling", "vision")


class VisionModel(Protocol):
    """Reads one rendered page. Return the page as Markdown, or raise (the page then stays unread).

    The call should enforce its own timeout: the engine stops waiting after
    GuruConfig.vision_timeout seconds a page, but it cannot cancel the call.
    """

    def __call__(self, png: bytes, prompt: str) -> str: ...


@dataclass(frozen=True)
class GuruConfig:
    """Which backends may run, and how. Every field has a working default.

    backends: names allowed to run (None: every backend that can run here). "text"
        is always kept: it is every page's fallback.
    vision_model: the model for the vision backend. None (the default) keeps vision
        off; passing one is the switch that turns it on.
    """

    backends: frozenset[str] | None = None

    # vision: the last resort, for pages every other backend failed to read
    vision_model: VisionModel | Callable[[bytes, str], str] | None = field(default=None, repr=False)
    vision_page_limit: int = 20  # most pages of one document sent to the model: caps the cost
    vision_timeout: float = 60.0  # seconds a page
    vision_dpi: int = 150
    vision_max_workers: int = 4  # pages in flight at once, process-wide

    # ocr: scanned pages (RapidOCR)
    ocr_dpi: int = 200
    ocr_min_score: float = 0.5

    # docling: formulas, code, forms, slides
    docling_models_path: str | None = None  # None: ~/.cache/docling/models, if downloaded
    docling_formulas: bool = True

    def allows(self, name: str) -> bool:
        return self.backends is None or name in self.backends or name == "text"

    def with_backends(self, *names: str) -> GuruConfig:
        """A copy allowing only these backends (plus text). Unknown names are logged and ignored."""
        return replace(self, backends=_known(names))

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        vision_model: VisionModel | Callable[[bytes, str], str] | None = None,
    ) -> GuruConfig:
        """Settings from environment variables; anything unset keeps its default.

            PDF_GURU_BACKENDS          comma-separated, e.g. "text,table,ocr" (unset: all)
            PDF_GURU_VISION_PAGE_LIMIT, PDF_GURU_VISION_TIMEOUT, PDF_GURU_VISION_DPI
            PDF_GURU_OCR_DPI, PDF_GURU_OCR_MIN_SCORE
            PDF_GURU_DOCLING_MODELS    folder of downloaded Docling models
            PDF_GURU_DOCLING_FORMULAS  true/false

        The vision model cannot come from the environment: pass it here.
        """
        env = os.environ if environ is None else environ

        def get(name: str, cast, default):
            raw = (env.get(f"PDF_GURU_{name}") or "").strip()
            if not raw:
                return default
            try:
                return cast(raw)
            except ValueError:
                logger.warning(f"PDF_GURU_{name}={raw!r} is not valid, using {default!r}")
                return default

        backends_setting = (env.get("PDF_GURU_BACKENDS") or "").strip()
        defaults = cls()
        return cls(
            backends=_known(backends_setting.split(",")) if backends_setting else None,
            vision_model=vision_model,
            vision_page_limit=get("VISION_PAGE_LIMIT", int, defaults.vision_page_limit),
            vision_timeout=get("VISION_TIMEOUT", float, defaults.vision_timeout),
            vision_dpi=get("VISION_DPI", int, defaults.vision_dpi),
            ocr_dpi=get("OCR_DPI", int, defaults.ocr_dpi),
            ocr_min_score=get("OCR_MIN_SCORE", float, defaults.ocr_min_score),
            docling_models_path=get("DOCLING_MODELS", os.path.expanduser, None),
            docling_formulas=get("DOCLING_FORMULAS", _boolean, defaults.docling_formulas),
        )


def _known(names) -> frozenset[str]:
    chosen = {n.strip().lower() for n in names if n and n.strip()}
    unknown = chosen - set(BACKEND_NAMES)
    if unknown:
        logger.warning(
            f"Unknown PDF backend(s) ignored: {', '.join(sorted(unknown))} (known: {', '.join(BACKEND_NAMES)})"
        )
    return frozenset((chosen & set(BACKEND_NAMES)) | {"text"})


def _boolean(raw: str) -> bool:
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(raw)
