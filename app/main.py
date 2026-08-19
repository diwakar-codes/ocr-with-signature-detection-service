import time

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.pipeline import kv_gliner, kv_layoutlmv3, preprocess
from app.pipeline.ocr import rapidocr_engine
from app.pipeline.signature import detector as signature_detector
from app.pipeline.signature import service as signature_service
from app.schemas import (
    DetectSignatureResponse,
    ExtractionEngine,
    ExtractResponse,
    ExtractTextResponse,
    KeyValuePair,
    ModelChoice,
    ROIBox,
)

_ENGINES = {
    ExtractionEngine.layoutlmv3: kv_layoutlmv3.extract_key_values,
    ExtractionEngine.gliner: kv_gliner.extract_key_values,
}

app = FastAPI(title="Dynamic Form Extraction Service")


@app.on_event("startup")
def _warm_models() -> None:
    """Models are lazily @lru_cache-loaded on first use — measured cold-start cost on
    this machine: RapidOCR 7.2s, YOLO11n 5.6s (vs. ~3s/~0.4s once warm). Left lazy,
    that entire cost lands on whichever request happens to arrive first; loading
    eagerly here instead means it's paid once at server startup, not by a real caller."""
    rapidocr_engine._engine()
    signature_detector._load(ModelChoice.yolo11n)
    kv_layoutlmv3._load()
    kv_gliner._load()


@app.get("/health")
def health():
    return {"status": "ok"}


async def _load_page(file: UploadFile) -> tuple[np.ndarray, float]:
    """Returns (page_image, preprocess_ms)."""
    file_bytes = await file.read()
    t0 = time.perf_counter()
    try:
        raw_page = preprocess.load_first_page(file_bytes, file.content_type or "")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read document: {exc}") from exc
    page = preprocess.normalize_page(raw_page)
    return page, (time.perf_counter() - t0) * 1000


def _extract_key_values(page: np.ndarray, engine: ExtractionEngine) -> tuple[dict[str, KeyValuePair], float]:
    """Returns (key_values, extraction_ms)."""
    t0 = time.perf_counter()
    raw_results = _ENGINES[engine](page)
    key_values = {
        key: KeyValuePair(
            value=r.value,
            value_type=r.value_type,
            valid=r.valid,
            key_bbox=ROIBox(x1=r.key_bbox.x1, y1=r.key_bbox.y1, x2=r.key_bbox.x2, y2=r.key_bbox.y2),
            value_bbox=ROIBox(x1=r.value_bbox.x1, y1=r.value_bbox.y1, x2=r.value_bbox.x2, y2=r.value_bbox.y2),
        )
        for key, r in raw_results.items()
    }
    return key_values, (time.perf_counter() - t0) * 1000


@app.post("/extract-text", response_model=ExtractTextResponse)
async def extract_text(
    file: UploadFile = File(...),
    extraction_engine: ExtractionEngine = Form(ExtractionEngine.layoutlmv3),
):
    """Dynamic key-value extraction only — no signature detection."""
    page, preprocess_ms = await _load_page(file)
    key_values, extraction_ms = _extract_key_values(page, extraction_engine)

    timing_ms = {"preprocess_ms": preprocess_ms, "extraction_ms": extraction_ms}
    timing_ms["total_ms"] = sum(timing_ms.values())

    return ExtractTextResponse(key_values=key_values, timing_ms=timing_ms)


@app.post("/detect-signature", response_model=DetectSignatureResponse)
async def detect_signature(
    file: UploadFile = File(...),
    signature_model: ModelChoice = Form(ModelChoice.yolo11n),
):
    """Signature presence + bounding-box detection only — no key-value extraction."""
    page, preprocess_ms = await _load_page(file)
    signatures, signature_timing = signature_service.detect(page, signature_model)

    timing_ms = {
        "preprocess_ms": preprocess_ms,
        **signature_timing,
        "total_ms": preprocess_ms + sum(signature_timing.values()),
    }
    return DetectSignatureResponse(signatures=signatures, timing_ms=timing_ms)


@app.post("/extract", response_model=ExtractResponse)
async def extract(
    file: UploadFile = File(...),
    extraction_engine: ExtractionEngine = Form(ExtractionEngine.layoutlmv3),
    signature_model: ModelChoice = Form(ModelChoice.yolo11n),
):
    """Combined: dynamic key-value extraction + signature detection in one pass."""
    page, preprocess_ms = await _load_page(file)
    key_values, extraction_ms = _extract_key_values(page, extraction_engine)
    signatures, signature_timing = signature_service.detect(page, signature_model)

    timing_ms = {
        "preprocess_ms": preprocess_ms,
        "extraction_ms": extraction_ms,
        **signature_timing,
    }
    timing_ms["total_ms"] = sum(timing_ms.values())
    return ExtractResponse(key_values=key_values, signatures=signatures, timing_ms=timing_ms)
