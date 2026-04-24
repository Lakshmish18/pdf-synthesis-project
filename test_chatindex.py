import sys
from pathlib import Path
from dotenv import load_dotenv

base = Path(__file__).resolve().parent.parent
load_dotenv(Path(__file__).resolve().parent / ".env")
sys.path.insert(0, str(base / "ChatIndex"))

from ctree import CTree

chunks = [
    "RAM is volatile memory used for active workloads and is cleared on shutdown.",
    "DRAM stores data in capacitors and needs refresh cycles; it is common as system memory.",
    "SRAM is faster and more expensive than DRAM, often used for CPU cache.",
    "More RAM improves multitasking by reducing disk swapping and paging delays.",
    "RAM capacity, speed, and latency all influence application responsiveness.",
]

tree = CTree(max_children=10)
for i, chunk in enumerate(chunks, 1):
    tree.add([
        {"role": "user", "content": f"RAM chunk {i}: {chunk}"},
        {"role": "assistant", "content": f"Noted. This chunk covers: {chunk}"},
    ])

tree.print_tree()
tree.save(str(Path(__file__).resolve().parent / "test_ctree.json"), save_conversation=True)
print("Saved CTree to ./test_ctree.json")
