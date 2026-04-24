import sys
from pathlib import Path

base = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base / "PageIndex"))
sys.path.insert(0, str(base / "ChatIndex"))

try:
    from pageindex import PageIndexClient, page_index
    print("PageIndex OK")
except ImportError as e:
    print(f"PageIndex import failed: {e}")

try:
    from ctree import CTree
    from retrieval.llm_tools import ChatIndexTools, query_ctree
    print("ChatIndex OK")
except ImportError as e:
    print(f"ChatIndex import failed: {e}")
