"""The furniture classes this project detects, and how other label sets map onto them."""

# Order matters: it is the class-id order used in training/data.yaml.
ROOM_CLASSES: list[str] = [
    "chair",
    "sofa",
    "bed",
    "table",
    "tv",
    "wardrobe",
    "refrigerator",
    "washing_machine",
    "fan",
]

# COCO-pretrained YOLO only knows 6 of our 9 classes. Used for the baseline
# (milestone M1) and for the "fine-tuned vs baseline" comparison.
COCO_TO_ROOM: dict[str, str] = {
    "chair": "chair",
    "couch": "sofa",
    "bed": "bed",
    "dining table": "table",
    "tv": "tv",
    "refrigerator": "refrigerator",
}

# Spelling variants that show up in public (e.g. Roboflow Universe) datasets.
ALIASES: dict[str, str] = {
    "couch": "sofa",
    "dining table": "table",
    "dining_table": "table",
    "desk": "table",
    "television": "tv",
    "tvmonitor": "tv",
    "fridge": "refrigerator",
    "washing machine": "washing_machine",
    "washer": "washing_machine",
    "ceiling fan": "fan",
    "ceiling_fan": "fan",
    "cupboard": "wardrobe",
    "almirah": "wardrobe",
    "closet": "wardrobe",
}


def normalize_label(name: str) -> str | None:
    """Return our canonical class name for a model/dataset label, or None if we don't track it."""
    key = name.strip().lower()
    if key in ROOM_CLASSES:
        return key
    return ALIASES.get(key) or ALIASES.get(key.replace("-", " "))
