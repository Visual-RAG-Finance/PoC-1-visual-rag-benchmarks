"""Page-level Docling TableFormer extraction and pixel-trimmed PNG rendering."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image

MAX_CROP_DIM = 1536
CROP_DPI = 180
CROP_PADDING_PT = 12.0


class DoclingPageExtractor:
    """Lazy-initialized Docling TableFormer extractor with per-page Markdown cache."""

    def __init__(
        self,
        cache_dir: Path,
        enabled: bool = True,
        artifacts_path: Path | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled and importlib.util.find_spec("docling") is not None
        self.artifacts_path = artifacts_path
        self._converter: Any = None
        self._init_error: str | None = None

    def _ensure_converter(self) -> Any:
        if self._converter is not None or self._init_error is not None:
            return self._converter
        try:
            from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
            options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
            options.table_structure_options.mode = TableFormerMode.ACCURATE
            if self.artifacts_path is not None and self.artifacts_path.is_dir():
                options.artifacts_path = self.artifacts_path.resolve()
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
            )
        except Exception as exc:  # pragma: no cover - defensive runtime fallback
            self._init_error = str(exc)
        return self._converter

    def extract_page(self, pdf_path: Path, doc_id: str, page_number: int) -> tuple[str | None, float]:
        """Extract single digital PDF page to Markdown via Docling, returning (text, seconds)."""
        if not self.enabled:
            return None, 0.0
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{doc_id}__p{page_number}.md"
        if cache_file.is_file():
            return cache_file.read_text(encoding="utf-8"), 0.0
        converter = self._ensure_converter()
        if converter is None:
            return None, 0.0
        start = perf_counter()
        try:
            from docling.datamodel.base_models import ConversionStatus

            result = converter.convert(pdf_path, page_range=(page_number, page_number))
            elapsed = perf_counter() - start
            if result.status == ConversionStatus.SUCCESS:
                markdown = result.document.export_to_markdown().strip()
                if markdown:
                    cache_file.write_text(markdown, encoding="utf-8")
                    return markdown, elapsed
        except Exception:  # pragma: no cover - fallback to PyMuPDF text
            return None, perf_counter() - start
        return None, perf_counter() - start


def trim_whitespace_pil(
    pil_img: Image.Image, threshold: int = 248, pad_px: int = 24
) -> Image.Image:
    """Trim uniform near-white outer margins in PIL pixel space without clipping rotated slides."""
    mask = pil_img.convert("L").point(lambda p: 0 if p >= threshold else 255)
    bbox = mask.getbbox()
    if bbox is None:
        return pil_img
    x0 = max(0, bbox[0] - pad_px)
    y0 = max(0, bbox[1] - pad_px)
    x1 = min(pil_img.width, bbox[2] + pad_px)
    y1 = min(pil_img.height, bbox[3] + pad_px)
    return pil_img.crop((x0, y0, x1, y1))


def render_page_crop(
    pdf_path: Path,
    page_number: int,
    *,
    route: str | None,
    rotation: int | None,
    max_dim: int,
    out_path: Path,
) -> tuple[bytes, list[int]]:
    """Render an upright, pixel-trimmed PNG crop for a single PDF page and save it to out_path."""
    import pymupdf

    use_pil_trim = True
    with pymupdf.open(pdf_path) as pdf:
        page = pdf[page_number - 1]
        if rotation is not None:
            page.set_rotation(int(rotation))

        crop_rect = None
        imgs = page.get_images(full=True)
        if route == "image" and len(imgs) == 1:
            try:
                img_bbox = page.get_image_bbox(imgs[0])
                page_area = max(1.0, float(page.rect.width * page.rect.height))
                ratio = float(img_bbox.width * img_bbox.height) / page_area
                if 0.15 <= ratio <= 0.80:
                    padded = pymupdf.Rect(
                        img_bbox.x0 - CROP_PADDING_PT,
                        img_bbox.y0 - CROP_PADDING_PT,
                        img_bbox.x1 + CROP_PADDING_PT,
                        img_bbox.y1 + CROP_PADDING_PT,
                    )
                    clipped = padded & page.rect
                    if not clipped.is_empty:
                        crop_rect = clipped
                        use_pil_trim = False
            except ValueError:
                crop_rect = None

        pix = (
            page.get_pixmap(clip=crop_rect, dpi=CROP_DPI, alpha=False)
            if crop_rect is not None
            else page.get_pixmap(dpi=CROP_DPI, alpha=False)
        )
        raw_png = pix.tobytes("png")

    with Image.open(io.BytesIO(raw_png)) as pil_img:
        if use_pil_trim:
            pil_img = trim_whitespace_pil(pil_img)
        width, height = pil_img.size
        if max(width, height) > max_dim:
            scale = max_dim / float(max(width, height))
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pil_img.save(out_path, format="PNG")
        final_size = list(pil_img.size)

    return out_path.read_bytes(), final_size
