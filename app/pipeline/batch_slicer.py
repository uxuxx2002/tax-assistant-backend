"""????????????"""
import os as _os, sys, glob, logging
sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", ".."))

from app.pipeline.slicer import DocumentSlicer
from app.pipeline.question_predictor import QuestionPredictor
from app.database.vector_store import vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def docx_to_text(path):
    from docx import Document
    doc = Document(path)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])


def batch_import(fagui_dir, data_dir):
    slicer = DocumentSlicer()
    predictor = QuestionPredictor()

    files = sorted(glob.glob(_os.path.join(fagui_dir, "*.docx")))
    total_slices = 0
    processed = 0
    skipped = 0

    for fpath in files:
        fname = _os.path.basename(fpath)
        name = _os.path.splitext(fname)[0]
        print("\n=== ??: {} ===".format(name))

        text = docx_to_text(fpath)
        if not text or len(text.strip()) < 50:
            print("  [??] ????")
            skipped += 1
            continue

        print("  ????: {} ??".format(len(text)))
        chunks = slicer.slice_document(text, source=name, title=name)
        chunks = predictor.predict_batch(chunks)

        texts_ = [c["text"] for c in chunks]
        metadatas_ = [c["metadata"] for c in chunks]
        vector_store.add_chunks(texts_, metadatas_)

        print("  ??: {} ?".format(len(chunks)))
        total_slices += len(chunks)
        processed += 1

    print("\n=== ?????===")
    print("  ????: {} ?".format(processed))
    print("  ????: {} ?".format(skipped))
    print("  ????: {} ?".format(total_slices))
    print("  ?????: {} ???".format(vector_store.count()))


if __name__ == "__main__":
    import sys as _sys
    fagui_dir = _sys.argv[1] if len(_sys.argv) > 1 else r"E:\codexwork\longwork\fagui"
    data_dir = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    batch_import(fagui_dir, data_dir)
