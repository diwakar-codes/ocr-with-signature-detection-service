"""GLiNER-based key-value extraction: a zero-shot NER model (urchade/gliner_small-v2.1)
searches the page's flattened OCR text for spans matching a fixed set of common
form-field entity types.

This is architecturally different from kv_layoutlmv3.py: GLiNER has no layout/
bounding-box awareness (it only ever sees the flat text string) and no way to discover
a document's own field names — it only ever looks for the entity types it's told to
look for. So results are keyed by those generic categories ("person name", "phone
number", ...), not by whatever label text actually appears next to the value on the
page. A category found more than once (e.g. two dates on the form) gets a "(2)"
suffix, same convention as the other engines.

Because GLiNER's output is character spans in flat text, not page positions, there is
no real on-page location for the "key" half of a result — the key is a category we
supplied, not text found on the page. key_bbox is set equal to value_bbox as the
least-misleading placeholder, not a real distinct label location.
"""

from functools import lru_cache

from app.pipeline import kv_extraction, value_typing
from app.pipeline.kv_extraction import KeyValueResult
from app.pipeline.ocr import rapidocr_engine
from app.pipeline.ocr.rapidocr_engine import OCRBox

_CHECKPOINT = "urchade/gliner_small-v2.1"
_LABELS = [
    "person name",
    "email address",
    "phone number",
    "date",
    "address",
    "amount",
    "id number",
    "organization",
    "signature",
]
_CONFIDENCE_THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _load():
    from gliner import GLiNER

    return GLiNER.from_pretrained(_CHECKPOINT)


def _text_with_offsets(image) -> tuple[str, list[tuple[int, int, OCRBox]]]:
    """Flattens the page to text (rows top-to-bottom, columns left-to-right within a
    row, same reading order as kv_extraction.ordered_boxes) while recording each box's
    [start, end) character range in the joined string — the only way to map a GLiNER
    span back to a page position, since GLiNER itself never sees box coordinates."""
    boxes = rapidocr_engine.run_page_ocr(image)
    parts: list[str] = []
    spans: list[tuple[int, int, OCRBox]] = []
    pos = 0
    for row in kv_extraction._cluster_rows(boxes):
        for segment in kv_extraction._split_columns(row):
            for i, box in enumerate(segment):
                if i > 0:
                    parts.append(" ")
                    pos += 1
                start = pos
                parts.append(box.text)
                pos += len(box.text)
                spans.append((start, pos, box))
        parts.append("\n")
        pos += 1
    return "".join(parts), spans


def _boxes_for_span(start: int, end: int, spans: list[tuple[int, int, OCRBox]]) -> list[OCRBox]:
    return [box for s, e, box in spans if s < end and e > start]


def _unique_key(key: str, used: dict[str, int]) -> str:
    if key not in used:
        used[key] = 1
        return key
    used[key] += 1
    return f"{key} ({used[key]})"


def extract_key_values(image) -> dict[str, KeyValueResult]:
    text, spans = _text_with_offsets(image)
    if not text.strip():
        return {}

    model = _load()
    entities = model.predict_entities(text, _LABELS, threshold=_CONFIDENCE_THRESHOLD)

    results: dict[str, KeyValueResult] = {}
    used_keys: dict[str, int] = {}
    for entity in entities:
        boxes = _boxes_for_span(entity["start"], entity["end"], spans)
        if not boxes:
            continue
        typed = value_typing.infer_and_clean(entity["text"])
        bbox = kv_extraction._bbox_union(boxes)
        results[_unique_key(entity["label"], used_keys)] = KeyValueResult(
            value=typed.value,
            value_type=typed.value_type,
            valid=typed.valid,
            key_bbox=bbox,
            value_bbox=bbox,
        )
    return results
