"""Whole-page RapidOCR: one detection+recognition pass over the entire page.

Dynamic key-value extraction has no fixed fields to filter recognition down to (an
earlier template-based version of this project restricted recognition to boxes near
known field ROIs, roughly halving latency) — since we don't know in advance what's a
label/value versus boilerplate, every detected box has to be recognized. Expect
whole-page recognition latency (seconds, not milliseconds, on CPU) as the real cost of
being template-free.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rapidocr_onnxruntime import RapidOCR


@dataclass(frozen=True)
class OCRBox:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    text: str
    score: float


@lru_cache(maxsize=1)
def _engine() -> RapidOCR:
    return RapidOCR()


def run_page_ocr(image: np.ndarray) -> list[OCRBox]:
    result, _ = _engine()(image)
    if not result:
        return []

    boxes: list[OCRBox] = []
    for polygon, text, score in result:
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        boxes.append(
            OCRBox(
                bbox=(int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))),
                text=text,
                score=float(score),
            )
        )
    return boxes
