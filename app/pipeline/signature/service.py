"""Signature presence detection: YOLO11 finds candidate regions anywhere on the page
(no fixed template ROI — that concept is gone along with the rest of the fixed-field
template system), then OpenCV ink-analysis scores each one for presence/confidence.

Returns one SignatureResult per detection, keyed "signature_0", "signature_1", ... in
descending confidence order — a page can genuinely have more than one signature (this
project's own sample form has an applicant signature and a separate DMA/office-use
signature).
"""

import time

import numpy as np

from app.pipeline.signature import detector, ink_analysis
from app.schemas import ModelChoice, ROIBox, SignatureResult


def _crop(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = roi
    return image[y1:y2, x1:x2]


def detect(
    page_image: np.ndarray,
    model_choice: ModelChoice,
) -> tuple[dict[str, SignatureResult], dict[str, float]]:
    """Returns ({"signature_N": result}, timing_ms) with keys 'signature_detection_ms'
    (the YOLO call) and 'opencv_ms' (ink-analysis scoring, summed across detections)."""
    t0 = time.perf_counter()
    detections = detector.detect_signatures(page_image, model_choice)
    detection_ms = (time.perf_counter() - t0) * 1000

    if not detections:
        result = SignatureResult(present=False, confidence=0.0, bbox=None, model_used=model_choice)
        return {"signature_0": result}, {"signature_detection_ms": detection_ms, "opencv_ms": 0.0}

    results: dict[str, SignatureResult] = {}
    total_opencv_ms = 0.0
    for i, (bbox, det_confidence) in enumerate(detections):
        crop = _crop(page_image, bbox)
        t0 = time.perf_counter()
        score = ink_analysis.score_crop(crop)
        total_opencv_ms += (time.perf_counter() - t0) * 1000

        present = score.present and det_confidence >= 0.07
        confidence = min(det_confidence, score.confidence) if present else 0.0
        results[f"signature_{i}"] = SignatureResult(
            present=present,
            confidence=confidence,
            bbox=ROIBox(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3]),
            model_used=model_choice,
        )
    return results, {"signature_detection_ms": detection_ms, "opencv_ms": total_opencv_ms}
