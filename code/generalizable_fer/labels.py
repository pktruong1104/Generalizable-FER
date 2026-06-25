"""Class labels and prompt templates used by RAF-DB style FER models."""

RAFDB_LABELS = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral",
]

PROMPT_TEMPLATES = [
    "a face showing {}",
    "a photo of a {} facial expression",
    "a person with a {} expression",
    "a cropped face expressing {}",
]
