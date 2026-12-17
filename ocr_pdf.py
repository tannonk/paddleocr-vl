#!/usr/bin/env python
"""OCR PDFs with PaddleOCR-VL-1.8 and rebuild document-level structure.

Usage: python ocr_pdf.py input.pdf|folder [-o DIR] [--settings FILE] [--force] [-v] [--server-url URL]
Requires the vLLM server from README step 1 to be running.

A folder means all *.pdf files directly inside it. PDFs that already have output are skipped
(--force: process them again). A PDF that fails is logged and the others continue.

Options come from settings/default.yaml. --settings FILE is laid on top of it,
so FILE only needs the keys it changes. Results go to <DIR>/<FILE name>/<pdf name>/.

Example usage:

    # process all PDFs in my_pdfs/ with default settings
    python ocr_pdf.py my_pdfs -o outputs

    # process one PDF with custom settings
    python ocr_pdf.py my_pdfs/document.pdf --settings settings/with_footers

"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import yaml
from tqdm import tqdm
from loguru import logger
from paddleocr import PaddleOCRVL

from ocr_config import Settings


def process(pipeline, cfg, pdf, output_dir):
    """OCR one PDF and write the results to output_dir.
    
    `save_to_markdown` and `save_to_json` are called on the results, so the output_dir will contain:
    - settings.yaml: the settings used for this run
    - pages/: one markdown file per page, with the raw OCR results
    - <pdf name>_res.md: the reconstructed document-level markdown
    - <pdf name>_res.json: the reconstructed document-level JSON. Note, PaddleOCR writes the json file with the _res suffix.
    """
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "settings.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))  # what this run used

    # 1) Page-level OCR (layout detection here, recognition on the vLLM server).
    pages = list(pipeline.predict(str(pdf), **cfg.predict))
    logger.debug(f"{pdf.name}: {len(pages)} pages")
    for res in pages:  # raw per-page markdown, kept for before/after comparison
        res.save_to_markdown(save_path=str(pages_dir))

    # 2) Document-level reconstruction: merge split tables, re-level headings,
    #    and concatenate all pages into one result.
    for res in pipeline.restructure_pages(pages, **cfg.restructure_pages):
        res.save_to_markdown(save_path=str(output_dir))
        res.save_to_json(save_path=str(output_dir))  # written last: marks the PDF as done


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path, help="PDF file, or folder of PDFs")
    ap.add_argument("-o", "--output-dir", type=Path, default=Path("outputs"), help="output directory")
    ap.add_argument("--settings", type=Path, help="YAML with changes to settings/default.yaml")
    ap.add_argument("-f", "--force", action="store_true", help="process PDFs again even if their output exists")
    ap.add_argument("-v", "--verbose", action="store_true", help="show DEBUG messages")
    ap.add_argument("--server-url", default="http://localhost:8118/v1")
    args = ap.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.verbose else "INFO")

    if args.input.is_dir():
        pdfs = sorted(args.input.glob("*.pdf"))
    elif args.input.is_file() and args.input.suffix.lower() == ".pdf":
        pdfs = [args.input]
    else:
        sys.exit(f"Not a PDF file or folder: {args.input}")
    if not pdfs:
        sys.exit(f"No PDF files in {args.input}")
    if args.settings and not args.settings.is_file():
        sys.exit(f"Settings file not found: {args.settings}")

    cfg = Settings.load(args.settings)
    run_name = args.settings.stem if args.settings else "default"
    jobs = []  # (pdf, output_dir) still to do
    for pdf in pdfs:
        output_dir = args.output_dir / run_name / pdf.stem
        if not args.force and (output_dir / f"{pdf.stem}_res.json").is_file():
            logger.info(f"Skipping existing {pdf.name} (done; use --force to redo)")
        else:
            jobs.append((pdf, output_dir))
    skipped = len(pdfs) - len(jobs)

    failed = []
    if jobs:  # load the models once, and only if there is work
        pipeline = PaddleOCRVL(
            **cfg.pipeline,
            pipeline_version="v1.8",
            vl_rec_backend="vllm-server",
            vl_rec_server_url=args.server_url,
        )
        for i, (pdf, output_dir) in enumerate(tqdm(jobs, desc="Processing PDFs", disable=args.verbose), 1):
            logger.debug(f"[{i}/{len(jobs)}] {pdf.name} -> {output_dir}")
            try:
                process(pipeline, cfg, pdf, output_dir)
            except Exception:  # one bad PDF must not stop the batch (Ctrl+C still does)
                logger.exception(f"FAILED {pdf.name}")
                failed.append(pdf)

    logger.info(f"done: {len(jobs) - len(failed)}, skipped: {skipped}, failed: {len(failed)}")
    if failed:
        logger.error("Failed files: " + ", ".join(p.name for p in failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
