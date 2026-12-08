"""Command line: `pdf-guru parse`, `pdf-guru classify`, `pdf-guru backends`.

    pdf-guru parse paper.pdf                    # Markdown to stdout, a summary to stderr
    pdf-guru parse paper.pdf -o paper.md --backends text,table
    pdf-guru classify paper.pdf                 # each page's type and why
    pdf-guru backends                           # which backends can run here, and why not

Settings come from PDF_GURU_* environment variables (see GuruConfig.from_env);
--backends overrides PDF_GURU_BACKENDS. Vision needs a model in code, so it is off here.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from . import __version__, build_backends, build_engine
from .config import BACKEND_NAMES, GuruConfig
from .document_info import read_document_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdf-guru", description="Parse PDFs page by page, each page with the cheapest backend that can read it.")
    parser.add_argument("--version", action="version", version=f"pdf-guru {__version__}")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="log routing decisions (-v) or everything (-vv)")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("parse", help="parse a PDF to Markdown")
    p.add_argument("pdf", type=Path)
    p.add_argument("-o", "--output", type=Path, help="write the Markdown here instead of stdout")
    p.add_argument("--backends", help=f"comma-separated, from: {', '.join(BACKEND_NAMES)} (text is always kept)")
    p.add_argument("--json", action="store_true", help="print a JSON object per page instead of Markdown")
    p.add_argument("--page-markers", action="store_true", help="put a '<!-- page N: backend -->' line before each page")

    c = commands.add_parser("classify", help="show each page's type and the reason, without parsing")
    c.add_argument("pdf", type=Path)

    commands.add_parser("backends", help="list the backends and whether each can run here")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=[logging.WARNING, logging.INFO, logging.DEBUG][min(args.verbose, 2)],
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    config = GuruConfig.from_env()
    if getattr(args, "backends", None):
        config = config.with_backends(*args.backends.split(","))

    if args.command == "backends":
        return _backends(config)
    if not args.pdf.is_file():
        print(f"pdf-guru: no such file: {args.pdf}", file=sys.stderr)
        return 2
    if args.command == "classify":
        return _classify(args.pdf, config)
    return _parse(args, config)


def _parse(args, config: GuruConfig) -> int:
    engine = build_engine(config)
    started = time.perf_counter()
    parsed = engine.parse(args.pdf.read_bytes(), source=str(args.pdf))
    elapsed = time.perf_counter() - started

    if args.json:
        out = "\n".join(json.dumps({"page": p.index + 1, "backend": p.backend, "content": p.content}) for p in parsed.pages)
    elif args.page_markers:
        out = "\n\n".join(f"<!-- page {p.index + 1}: {p.backend} -->\n{p.content.strip()}" for p in parsed.pages)
    else:
        out = parsed.markdown
    if args.output:
        args.output.write_text(out + "\n")
    else:
        sys.stdout.write(out + "\n")

    used = ", ".join(f"{n} {name}" for name, n in Counter(p.backend for p in parsed.pages).items())
    empty = sum(1 for p in parsed.pages if not p.content.strip())
    print(
        f"{args.pdf.name}: {parsed.info.page_count} pages in {elapsed:.2f} s ({used})"
        + (f", {empty} empty" if empty else "")
        + (f" -> {args.output}" if args.output else ""),
        file=sys.stderr,
    )
    return 0


def _classify(path: Path, config: GuruConfig) -> int:
    pdf = path.read_bytes()
    engine = build_engine(config)
    info = read_document_info(pdf)
    width = len(str(info.page_count))
    for index, c in enumerate(engine.classifier.classify(pdf, info.page_count)):
        backend = engine.registry.select(c.page_type).name
        print(f"page {index + 1:>{width}}  {c.page_type.value:<8} -> {backend:<8} {c.reason}")
    return 0


def _backends(config: GuruConfig) -> int:
    built = {b.name: b for b in build_backends(config)}
    for name in BACKEND_NAMES:
        backend = built.get(name)
        if backend is None:
            print(f"  -  {name:<8} not allowed by the configured backends")
            continue
        status = backend.is_available()
        mark, why = ("ok", "") if status else ("no", getattr(status, "reason", ""))
        print(f"  {mark:<2} {name:<8} cost {backend.cost:<4} {why}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
