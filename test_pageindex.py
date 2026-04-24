import json
import sys
from pathlib import Path
from dotenv import load_dotenv

base = Path(__file__).resolve().parent.parent
load_dotenv(Path(__file__).resolve().parent / ".env")
sys.path.insert(0, str(base / "PageIndex"))
sys.path.insert(0, str(base / "ChatIndex"))

from pageindex import page_index

pdf_path = Path(__file__).resolve().parent / "pdfs" / "RAM_basics_doc1.pdf"
result = page_index(
    doc=str(pdf_path),
    if_add_node_id="yes",
    if_add_node_summary="yes",
    if_add_doc_description="yes",
    if_add_node_text="no",
)

print(json.dumps(result.get("structure", []), indent=2, ensure_ascii=False))

output_path = Path(__file__).resolve().parent / "test_tree.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print(f"Saved tree to: {output_path}")
