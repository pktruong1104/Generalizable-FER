"""Demo-ready components for Generalizable Facial Expression Recognition."""

from .labels import RAFDB_LABELS
from .model import CafeFER, load_cafe_checkpoint
from .inference import ExpressionRecognizer

__all__ = ["CafeFER", "ExpressionRecognizer", "RAFDB_LABELS", "load_cafe_checkpoint"]
