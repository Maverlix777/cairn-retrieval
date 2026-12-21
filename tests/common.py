from pathlib import Path

from cairn.pipeline import Pipeline
from cairn.store import Store

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "examples" / "demo_corpus"
QUESTIONS = ROOT / "examples" / "questions.json"


def demo_pipeline() -> Pipeline:
    store = Store(":memory:")
    store.add_directory(CORPUS)
    return Pipeline.demo(store)
