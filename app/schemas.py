from enum import Enum

from pydantic import BaseModel


class ModelChoice(str, Enum):
    yolo11n = "yolo11n"
    yolo11s = "yolo11s"


class ExtractionEngine(str, Enum):
    layoutlmv3 = "layoutlmv3"  # FUNSD-finetuned transformer, app/pipeline/kv_layoutlmv3.py
    # Zero-shot NER over flat OCR text (app/pipeline/kv_gliner.py) — no layout/bbox
    # awareness and no field-name discovery, so results are keyed by a fixed set of
    # generic categories (person name, email address, ...), not the document's own
    # label text. A genuinely different tradeoff from layoutlmv3, not a strict upgrade.
    gliner = "gliner"


class ROIBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class SignatureResult(BaseModel):
    present: bool
    confidence: float
    bbox: ROIBox | None
    model_used: ModelChoice | None


class KeyValuePair(BaseModel):
    value: str
    # Inferred from the value's shape via regex — "email", "phone", "pincode",
    # "amount", "date", "alnum_code", or "text" for anything that matched no
    # recognized pattern. See app/pipeline/value_typing.py.
    value_type: str
    valid: bool
    key_bbox: ROIBox
    value_bbox: ROIBox


class ExtractTextResponse(BaseModel):
    key_values: dict[str, KeyValuePair]
    timing_ms: dict[str, float]


class DetectSignatureResponse(BaseModel):
    # Keyed "signature_0", "signature_1", ... in descending confidence order — a page
    # can genuinely have more than one signature, so this isn't a single result.
    signatures: dict[str, SignatureResult]
    timing_ms: dict[str, float]


class ExtractResponse(BaseModel):
    key_values: dict[str, KeyValuePair]
    signatures: dict[str, SignatureResult]
    timing_ms: dict[str, float]
