"""LayoutLMv3-based key-value extraction — the sole KV engine now that the heuristic
engine and NuExtract refinement pass have been removed.

A FUNSD-finetuned LayoutLMv3 classifies each OCR word as QUESTION/ANSWER/HEADER (BIO
tagging: B-/I- prefix + type), grouped into entities, then each QUESTION entity is
paired with an ANSWER.

Linking approach: entities are built by walking the page in reading order (rows
top-to-bottom, columns left-to-right within a row — see kv_extraction.ordered_boxes),
so a QUESTION is paired with whichever ANSWER immediately follows it in that same
order, not whichever ANSWER is spatially nearest across the whole page. The earlier
version of this module used nearest-distance matching and cross-wired dense rows on
the real test form (e.g. Floor/Wing/Plot No./Sector No. all on one line got their
values swapped between labels) even though the BIO labels themselves were correct —
distance-based scoring has no notion of "next in this row," so a slightly-closer wrong
answer could out-score the right one. Sequential reading-order pairing doesn't have
that failure mode: it only ever considers the next answer, never a farther one. A
same-row-or-close-below sanity check still guards against grabbing an unrelated answer
from a genuinely new section if a question has no real answer at all.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch

from app.pipeline import kv_extraction, value_typing
from app.pipeline.kv_extraction import BBox, KeyValueResult
from app.pipeline.ocr.rapidocr_engine import OCRBox

_CHECKPOINT = "HYPJUDY/layoutlmv3-base-finetuned-funsd"
_BASE_CHECKPOINT = "microsoft/layoutlmv3-base"
_FUNSD_LABELS = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]

# How far a candidate answer may sit from its question and still be trusted: small
# y-gap for a same-row answer to the right, or a slightly larger gap for a label-above/
# value-below layout. Purely a safety bound against pairing a question with unrelated
# content from a new section — sequential order does the actual matching.
_MAX_LINK_ROW_GAP_PX = 8
_MAX_LINK_BELOW_GAP_PX = 40


@lru_cache(maxsize=1)
def _load():
    # The community FUNSD checkpoint ships a tokenizer but no preprocessor_config.json,
    # so the image processor has to come from the base checkpoint instead of using
    # LayoutLMv3Processor.from_pretrained() on the fine-tuned one directly.
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3ImageProcessor, LayoutLMv3TokenizerFast

    image_processor = LayoutLMv3ImageProcessor.from_pretrained(_BASE_CHECKPOINT, apply_ocr=False)
    tokenizer = LayoutLMv3TokenizerFast.from_pretrained(_CHECKPOINT)
    model = LayoutLMv3ForTokenClassification.from_pretrained(_CHECKPOINT)
    # The checkpoint's own config.id2label only has generic LABEL_0.. LABEL_6 — the
    # real FUNSD label set is standard for this checkpoint family but isn't recorded
    # in its config, so it has to be hardcoded rather than read back.
    model.config.id2label = dict(enumerate(_FUNSD_LABELS))
    model.config.label2id = {label: i for i, label in enumerate(_FUNSD_LABELS)}
    model.eval()
    return image_processor, tokenizer, model


def _normalize_box(bbox: tuple[int, int, int, int], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = bbox
    return [
        int(1000 * x1 / width),
        int(1000 * y1 / height),
        int(1000 * x2 / width),
        int(1000 * y2 / height),
    ]


def _bio_and_type(label: str) -> tuple[str, str] | None:
    """None for O/HEADER — only QUESTION/ANSWER form key-value entities."""
    if label in ("O", "B-HEADER", "I-HEADER"):
        return None
    prefix, entity_type = label.split("-", 1)
    return prefix, entity_type


@dataclass
class _Entity:
    label: str  # "QUESTION" or "ANSWER"
    boxes: list[OCRBox]

    @property
    def text(self) -> str:
        return " ".join(b.text for b in self.boxes)

    @property
    def bbox(self) -> BBox:
        return kv_extraction._bbox_union(self.boxes)


def _group_entities(boxes: list[OCRBox], word_labels: list[str]) -> list[_Entity]:
    entities: list[_Entity] = []
    current: _Entity | None = None
    current_type: str | None = None
    for box, label in zip(boxes, word_labels):
        parsed = _bio_and_type(label)
        if parsed is None:
            current, current_type = None, None
            continue
        prefix, entity_type = parsed
        # A new entity starts on a "B-" prefix, or when an "I-" prefix's type doesn't
        # match the entity in progress — checking only "type changed" (and not the B-
        # prefix) let adjacent same-type entities merge into one nonsense multi-label
        # entity, since e.g. five separate QUESTION labels in a row all share the type.
        starts_new_entity = prefix == "B" or (prefix == "I" and entity_type != current_type)
        if starts_new_entity:
            current = _Entity(label=entity_type, boxes=[box])
            entities.append(current)
            current_type = entity_type
        elif current is not None:
            current.boxes.append(box)
    return entities


def _link_entities(entities: list[_Entity]) -> list[tuple[_Entity, _Entity]]:
    pairs: list[tuple[_Entity, _Entity]] = []
    pending_question: _Entity | None = None
    for entity in entities:
        if entity.label == "QUESTION":
            pending_question = entity
            continue
        if entity.label != "ANSWER" or pending_question is None:
            continue
        qb, ab = pending_question.bbox, entity.bbox
        q_cy, a_cy = (qb.y1 + qb.y2) / 2, (ab.y1 + ab.y2) / 2
        same_row = abs(q_cy - a_cy) <= _MAX_LINK_ROW_GAP_PX
        close_below = 0 <= (a_cy - qb.y2) <= _MAX_LINK_BELOW_GAP_PX
        if same_row or close_below:
            pairs.append((pending_question, entity))
        # Whether linked or dropped as implausible, this question's search is over —
        # never reach past the very next answer.
        pending_question = None
    return pairs


def _unique_key(key: str, used: dict[str, int]) -> str:
    if key not in used:
        used[key] = 1
        return key
    used[key] += 1
    return f"{key} ({used[key]})"


def extract_key_values(image) -> dict[str, KeyValueResult]:
    boxes = kv_extraction.ordered_boxes(image)
    if not boxes:
        return {}

    image_processor, tokenizer, model = _load()
    height, width = image.shape[:2]
    normalized_boxes = [_normalize_box(b.bbox, width, height) for b in boxes]
    words = [b.text for b in boxes]

    # LayoutLMv3TokenizerFast treats a list-of-strings `text` as pre-tokenized words
    # whenever `boxes` is also given — it doesn't accept (or need) is_split_into_words,
    # unlike a generic fast tokenizer.
    encoding = tokenizer(
        words,
        boxes=normalized_boxes,
        return_tensors="pt",
        truncation=True,
    )
    pixel_values = image_processor(image, return_tensors="pt").pixel_values

    with torch.no_grad():
        outputs = model(**encoding, pixel_values=pixel_values)
    predictions = outputs.logits.argmax(-1).squeeze().tolist()

    word_ids = encoding.word_ids(batch_index=0)
    word_labels: list[str | None] = [None] * len(words)
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is not None and word_labels[word_idx] is None:
            word_labels[word_idx] = model.config.id2label[predictions[token_idx]]
    resolved_labels = [label or "O" for label in word_labels]

    entities = _group_entities(boxes, resolved_labels)
    pairs = _link_entities(entities)

    results: dict[str, KeyValueResult] = {}
    used_keys: dict[str, int] = {}
    for question, answer in pairs:
        key_text = question.text.strip()
        if not key_text:
            continue
        typed = value_typing.infer_and_clean(answer.text)
        results[_unique_key(key_text, used_keys)] = KeyValueResult(
            value=typed.value,
            value_type=typed.value_type,
            valid=typed.valid,
            key_bbox=question.bbox,
            value_bbox=answer.bbox,
        )
    return results
