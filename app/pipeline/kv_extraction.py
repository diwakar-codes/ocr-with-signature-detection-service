"""Shared page-layout utilities: clusters RapidOCR's flat box list into visual rows and
column segments, purely from coordinates (no field/label logic here — that lives in
whichever extraction engine consumes this, currently app/pipeline/kv_layoutlmv3.py).
"""

import statistics
from dataclasses import dataclass

from app.pipeline.ocr import rapidocr_engine
from app.pipeline.ocr.rapidocr_engine import OCRBox

_ROW_TOLERANCE_PX = 8
_MIN_COLUMN_GAP_PX = 80


@dataclass(frozen=True)
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class KeyValueResult:
    value: str
    value_type: str
    valid: bool
    key_bbox: BBox
    value_bbox: BBox


def _cluster_rows(boxes: list[OCRBox], row_tolerance_px: int = _ROW_TOLERANCE_PX) -> list[list[OCRBox]]:
    if not boxes:
        return []
    boxes_sorted = sorted(boxes, key=lambda b: (b.bbox[1] + b.bbox[3]) / 2)
    rows: list[dict] = []
    for b in boxes_sorted:
        cy = (b.bbox[1] + b.bbox[3]) / 2
        # Anchor to the row's first box, not a running average: an average can drift
        # far enough, one close box at a time, to merge lines that are visually and
        # semantically distinct (confirmed on a real form).
        if rows and abs(cy - rows[-1]["anchor_y"]) <= row_tolerance_px:
            rows[-1]["boxes"].append(b)
        else:
            rows.append({"anchor_y": cy, "boxes": [b]})

    result = []
    for row in rows:
        row["boxes"].sort(key=lambda b: b.bbox[0])
        result.append(row["boxes"])
    return result


def _split_columns(row: list[OCRBox], min_gap_px: int = _MIN_COLUMN_GAP_PX) -> list[list[OCRBox]]:
    """Splits an x-sorted row at gaps much larger than the row's typical spacing, so
    unrelated side-by-side sections at the same height aren't treated as one line."""
    if len(row) <= 1:
        return [row]

    gaps = [row[i + 1].bbox[0] - row[i].bbox[2] for i in range(len(row) - 1)]
    typical_gap = statistics.median(gaps) if gaps else 0
    threshold = max(min_gap_px, typical_gap * 4)

    segments: list[list[OCRBox]] = [[row[0]]]
    for box, gap in zip(row[1:], gaps):
        if gap > threshold:
            segments.append([])
        segments[-1].append(box)
    return segments


def _bbox_union(boxes: list[OCRBox]) -> BBox:
    x1 = min(b.bbox[0] for b in boxes)
    y1 = min(b.bbox[1] for b in boxes)
    x2 = max(b.bbox[2] for b in boxes)
    y2 = max(b.bbox[3] for b in boxes)
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2)


def ordered_boxes(image) -> list[OCRBox]:
    """Flattens the page into reading order: rows top-to-bottom, then column segments
    and boxes left-to-right within each row."""
    boxes = rapidocr_engine.run_page_ocr(image)
    ordered: list[OCRBox] = []
    for row in _cluster_rows(boxes):
        for segment in _split_columns(row):
            ordered.extend(segment)
    return ordered
