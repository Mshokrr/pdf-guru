"""Vision model: the last resort, for pages every other backend failed to read.

Each page is rendered to a PNG with pypdfium2 and handed to a vision model you
inject, which writes the page back as Markdown. pdf-guru holds no provider, model
name or API key of its own: the model is any callable `(png, prompt) -> str`.
For a LangChain chat model, wrap it in pdf_guru.integrations.langchain.LangChainVisionModel.

Off unless a model is given, because it costs money per page and sends the page
to an outside service:

    build_engine(GuruConfig(vision_model=my_model))

Without a model it is unavailable: the engine drops it and keeps the other
backends' results.
"""

import io
import logging
from collections.abc import Callable, Sequence

import pypdfium2 as pdfium

from ..deadline import out_of_time
from ..models import PageResult, PageType
from ..pdfium_utils import PDFIUM_LOCK
from .availability import AVAILABLE, Availability, unavailable

logger = logging.getLogger(__name__)

PROMPT = (
    "This image is one page of a PDF. Transcribe it to Markdown, in reading order. "
    "Keep every word and number. Write tables as Markdown tables and equations as LaTeX. "
    "Describe each figure or chart in one or two sentences, in square brackets. "
    "Reply with the page content only, no comments."
)


class VisionBackend:
    name = "vision"
    cost = 100  # cents and seconds per page, versus milliseconds: always the last resort
    handles = frozenset[PageType](PageType)  # it can read any page; the registry only reaches it when others fail
    max_workers = 4  # waits on the network: several pages in flight, capped for rate limits and cost
    page_limit = 20  # most pages of one document it may read: caps the cost (set per instance in __init__)
    timeout = 60.0  # seconds a page (set per instance in __init__)

    def __init__(
        self,
        model: Callable[[bytes, str], str] | None = None,
        *,
        dpi: int = 150,
        timeout: float = 60,
        page_limit: int = 20,
        max_workers: int = 4,
        prompt: str = PROMPT,
    ):
        """model: reads one page, `(png_bytes, prompt) -> markdown`; None keeps this backend off.
        timeout: seconds per page. page_limit: most pages of one document it may read, to cap
        the cost (the engine enforces it across every call for that document)."""
        self.model = model
        self.dpi = dpi
        self.timeout = timeout
        self.page_limit = page_limit
        self.max_workers = max_workers
        self.prompt = prompt

    def is_available(self) -> Availability:
        if self.model is None:
            return unavailable("no vision model given (pass GuruConfig(vision_model=...) to use it)")
        return AVAILABLE

    def parse(self, pdf: bytes, pages: Sequence[int]) -> list[PageResult]:
        results = []
        with PDFIUM_LOCK:
            document = pdfium.PdfDocument(pdf)
        try:
            for index in pages:
                if out_of_time():  # over budget: the pages not read come back empty
                    results.append(PageResult(index=index, content="", backend=self.name))
                    continue
                with PDFIUM_LOCK:  # render under the lock; call the model outside it
                    image = _render_png(document, index, self.dpi)
                results.append(PageResult(index=index, content=self._read(image, index), backend=self.name))
        finally:
            with PDFIUM_LOCK:
                document.close()
        return results

    def _read(self, png: bytes, index: int) -> str:
        if self.model is None:
            return ""
        try:
            return (self.model(png, self.prompt) or "").strip()
        except Exception as e:  # timeout, rate limit, rejected key...: this page stays unread
            logger.warning(f"Vision model failed on page {index + 1}: {e}")
            return ""


def _render_png(document: pdfium.PdfDocument, index: int, dpi: int) -> bytes:
    page = document[index]
    try:
        buffer = io.BytesIO()
        page.render(scale=dpi / 72).to_pil().save(buffer, format="PNG")
        return buffer.getvalue()
    finally:
        page.close()
