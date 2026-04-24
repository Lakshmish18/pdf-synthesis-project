import sys
from pathlib import Path

# Local module wiring for cloned (non-PyPI) repositories.
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "PageIndex"))
sys.path.insert(0, str(BASE / "ChatIndex"))

import asyncio
import hashlib
import json
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import chromadb
import fitz
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from ctree import CTree, TopicNode
from pageindex import page_index

load_dotenv(Path(__file__).resolve().parent / ".env")

APP_DIR = Path(__file__).resolve().parent
PDF_DIR = Path(os.getenv("PDF_DIR", "./pdfs")).resolve()
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "./chroma_db")).resolve()
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./output")).resolve()
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "30"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TREES_DIR = APP_DIR / "trees"
INDEXED_FILES_PATH = APP_DIR / "indexed_files.json"
CHUNK_STORE_PATH = APP_DIR / "chunks.jsonl"
WEAK_RELATED_TERMS = {
    "model",
    "data",
    "system",
    "method",
    "study",
    "analysis",
    "approach",
    "result",
    "performance",
}
EXPERT_SYSTEM_PROMPT = """You are an expert technical writer and
subject matter expert. Your job is to write authoritative,
high-quality reference content.

You will receive raw extracted text chunks from multiple
documents about a specific topic. These chunks may contain:
- Repeated information worded differently
- Incomplete sentences from PDF extraction
- Overlapping facts from different sources

Your task:
1. Read ALL the chunks carefully
2. Identify every unique piece of information
3. Discard anything repeated or redundant
4. Write a single, flowing, well-structured section of
   400-600 words that covers ALL unique information
5. Write in clear, professional prose — no bullet points,
   no lists, no headers inside the section
6. Do NOT mention sources, documents, or PDFs
7. Do NOT use phrases like "according to the text" or
   "the document states"
8. Write as if YOU are the expert explaining this topic
9. Every sentence must add new information — no filler,
   no repetition
10. Use precise technical language appropriate for the topic"""

app = FastAPI(title="PDF Synthesis API")


# Ensure all required runtime directories/files exist.
def ensure_paths() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TREES_DIR.mkdir(parents=True, exist_ok=True)
    if not INDEXED_FILES_PATH.exists():
        INDEXED_FILES_PATH.write_text("[]", encoding="utf-8")
    if not CHUNK_STORE_PATH.exists():
        CHUNK_STORE_PATH.write_text("", encoding="utf-8")


# Load indexed filenames used for incremental indexing.
def load_indexed_files() -> set[str]:
    try:
        return set(json.loads(INDEXED_FILES_PATH.read_text(encoding="utf-8")))
    except Exception:
        return set()


# Save indexed filenames after indexing pass completes.
def save_indexed_files(indexed_files: set[str]) -> None:
    INDEXED_FILES_PATH.write_text(
        json.dumps(sorted(indexed_files), indent=2), encoding="utf-8"
    )


# Return/create the persistent Chroma collection for page chunks.
def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name="pdf_chunks")


# Create deterministic MD5 ID for one chunk payload.
def chunk_id(text: str, filename: str, page: int, start_word: int) -> str:
    raw = f"{filename}|{page}|{start_word}|{text}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


# Extract raw page text from one PDF using PyMuPDF.
def extract_pages(pdf_path: Path) -> List[Dict[str, Any]]:
    pages: List[Dict[str, Any]] = []
    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc, start=1):
            pages.append({"filename": pdf_path.name, "page": i, "text": page.get_text("text")})
    finally:
        doc.close()
    return pages


# Chunk one page into 400-word overlapping chunks.
def chunk_page_text(
    filename: str, page: int, text: str, chunk_size: int = 400, overlap: int = 80
) -> List[Dict[str, Any]]:
    words = text.split()
    chunks: List[Dict[str, Any]] = []
    if not words:
        print(f"[chunking] {filename} page {page}: empty or whitespace-only text, produced 0 chunks")
        return chunks
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        end = min(len(words), start + chunk_size)
        segment = " ".join(words[start:end]).strip()
        if not segment:
            continue
        cid = chunk_id(segment, filename, page, start)
        chunks.append(
            {
                "id": cid,
                "text": segment,
                "filename": filename,
                "page": page,
                "start_word": start,
                "end_word": end,
            }
        )
        if end == len(words):
            break
    print(
        f"[chunking] {filename} page {page}: {len(words)} words -> {len(chunks)} chunks "
        f"(chunk_size={chunk_size}, overlap={overlap})"
    )
    return chunks


# Read all locally persisted chunks from jsonl store.
def load_chunk_store() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not CHUNK_STORE_PATH.exists():
        return out
    with CHUNK_STORE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                out[row["id"]] = row
            except Exception:
                continue
    return out


# Append newly indexed chunk rows into local jsonl store.
def append_chunk_store(chunks: List[Dict[str, Any]]) -> None:
    if not chunks:
        return
    with CHUNK_STORE_PATH.open("a", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# Add chunks to ChromaDB in batches of 100 while skipping already-indexed IDs.
def add_chunks_to_chroma(collection, chunks: List[Dict[str, Any]]) -> Tuple[int, int]:
    added = 0
    existing_total = 0
    for i in range(0, len(chunks), 100):
        batch = chunks[i : i + 100]
        ids = [c["id"] for c in batch]
        existing = collection.get(ids=ids, include=[])
        existing_ids = set(existing.get("ids", []))
        existing_total += len(existing_ids)
        to_add = [c for c in batch if c["id"] not in existing_ids]
        print(
            f"[chroma] batch {i//100 + 1}: total={len(batch)} existing={len(existing_ids)} new={len(to_add)}"
        )
        if not to_add:
            continue
        collection.add(
            ids=[c["id"] for c in to_add],
            documents=[c["text"] for c in to_add],
            metadatas=[
                {
                    "filename": c["filename"],
                    "page": c["page"],
                    "start_word": c["start_word"],
                    "end_word": c["end_word"],
                    "md5": c["id"],
                }
                for c in to_add
            ],
        )
        added += len(to_add)
    return added, existing_total


# Build PageIndex tree for one PDF and save tree JSON for reuse.
def index_with_pageindex(pdf_path: Path) -> Dict[str, Any]:
    result = page_index(
        doc=str(pdf_path),
        if_add_node_id="yes",
        if_add_node_summary="yes",
        if_add_doc_description="yes",
        if_add_node_text="no",
    )
    out_path = TREES_DIR / f"{pdf_path.stem}_tree.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


# Index all PDFs incrementally and keep processing on per-file failures.
def run_indexing(pdf_folder: Path) -> Dict[str, Any]:
    ensure_paths()
    collection = get_collection()
    indexed_files = load_indexed_files()
    all_pdfs = sorted([p for p in pdf_folder.glob("*.pdf") if p.is_file()])
    total_chunks_added = 0
    total_chunks_existing = 0
    total_chunks_produced = 0
    new_chunk_rows: List[Dict[str, Any]] = []
    for idx, pdf in enumerate(all_pdfs, start=1):
        if pdf.name in indexed_files:
            print(f"[index] Skipping already indexed file: {pdf.name}")
            continue
        print(f"Indexing file {idx} of {len(all_pdfs)}: {pdf.name}")
        try:
            page_rows = extract_pages(pdf)
            chunks: List[Dict[str, Any]] = []
            for page_row in page_rows:
                page_chunks = chunk_page_text(
                    filename=page_row["filename"],
                    page=page_row["page"],
                    text=page_row["text"],
                )
                chunks.extend(page_chunks)
            total_chunks_produced += len(chunks)
            print(f"[index] {pdf.name}: produced {len(chunks)} chunks before Chroma dedupe")
            added, existing = add_chunks_to_chroma(collection, chunks)
            total_chunks_added += added
            total_chunks_existing += existing
            print(
                f"[index] {pdf.name}: added {added} new chunks, reused {existing} existing chunks in ChromaDB"
            )
            # Keep all chunk rows in local store even if some were already in Chroma.
            new_chunk_rows.extend(chunks)
            index_with_pageindex(pdf)
            indexed_files.add(pdf.name)
        except Exception as exc:
            print(f"Warning: failed to index {pdf.name}: {exc}")
            continue
    append_chunk_store(new_chunk_rows)
    save_indexed_files(indexed_files)
    return {
        "status": "done",
        "total_pdfs": len(indexed_files),
        "total_chunks": total_chunks_added + total_chunks_existing,
        "total_chunks_added": total_chunks_added,
        "total_chunks_existing": total_chunks_existing,
        "total_chunks_produced": total_chunks_produced,
    }


# Traverse one tree and collect relevant page ranges for a keyword.
def extract_keyword_ranges(structure: List[Dict[str, Any]], keyword: str) -> List[Tuple[int, int]]:
    matches: List[Tuple[int, int]] = []
    low = keyword.lower()

    def walk(nodes: List[Dict[str, Any]]) -> None:
        for node in nodes:
            text_blob = " ".join(
                [
                    str(node.get("title", "")),
                    str(node.get("summary", "")),
                    str(node.get("prefix_summary", "")),
                    str(node.get("text", "")),
                ]
            ).lower()
            if low in text_blob:
                start = node.get("start_index")
                end = node.get("end_index")
                if isinstance(start, int) and isinstance(end, int):
                    matches.append((start, end))
            if isinstance(node.get("nodes"), list):
                walk(node["nodes"])

    walk(structure)
    return matches


# Build keyword and closely related lexical terms for relevance filtering.
def build_related_terms(keyword: str) -> List[str]:
    key = keyword.strip().lower()
    terms = {key}
    if key == "ram":
        terms.update(
            {
                "random access memory",
                "memory module",
                "memory",
                "dram",
                "sram",
                "ddr",
                "volatile memory",
                "cache memory",
            }
        )
    elif key == "machine learning":
        terms.update(
            {
                "neural network",
                "deep learning",
                "training",
                "model",
                "dataset",
                "classification",
                "regression",
                "supervised",
                "unsupervised",
                "gradient descent",
                "backpropagation",
                "epoch",
                "loss function",
                "accuracy",
                "inference",
            }
        )
    elif key == "blockchain":
        terms.update(
            {
                "distributed ledger",
                "bitcoin",
                "ethereum",
                "smart contract",
                "cryptocurrency",
                "consensus",
                "hash",
                "block",
                "chain",
                "decentralized",
                "mining",
                "wallet",
                "transaction",
            }
        )
    elif key == "dna" or key == "genetics":
        terms.update(
            {
                "chromosome",
                "gene",
                "mutation",
                "crispr",
                "helix",
                "nucleotide",
                "genome",
                "allele",
                "protein",
                "rna",
            }
        )
    elif key == "climate change":
        terms.update(
            {
                "greenhouse",
                "global warming",
                "carbon",
                "emission",
                "renewable energy",
                "fossil fuel",
                "temperature",
                "atmosphere",
                "sea level",
                "solar",
            }
        )
    elif key == "cooking":
        terms.update(
            {
                "recipe",
                "ingredient",
                "nutrition",
                "food",
                "meal",
                "diet",
                "calorie",
                "protein",
                "vitamin",
                "cuisine",
            }
        )
    elif key == "python":
        terms.update(
            {
                "programming",
                "function",
                "class",
                "decorator",
                "loop",
                "variable",
                "library",
                "pip",
                "module",
                "syntax",
            }
        )
    elif key == "stock market":
        terms.update(
            {
                "equity",
                "bond",
                "portfolio",
                "dividend",
                "p/e ratio",
                "investment",
                "trading",
                "shares",
                "index",
                "volatility",
            }
        )
    return sorted(t for t in terms if t)


# Check if text contains the keyword or related lexical terms.
def text_matches_terms(text: str, terms: List[str]) -> bool:
    low = text.lower()
    return any(term in low for term in terms)


# Return True for exact keyword presence (word-boundary for short single-word keywords).
def has_exact_keyword(text: str, keyword: str) -> bool:
    source = text.lower()
    key = keyword.strip().lower()
    if not key:
        return False
    # Avoid substring false-positives for short terms like "ram".
    if " " not in key and len(key) <= 4:
        # Exclude hyphenated compounds such as "word-ram".
        return bool(re.search(rf"(?<![a-z0-9-]){re.escape(key)}(?![a-z0-9-])", source))
    return key in source


# Count exact keyword occurrences (token-aware for single-word keywords).
def count_keyword_occurrences(text: str, keyword: str) -> int:
    source = text.lower()
    key = keyword.strip().lower()
    if not key:
        return 0
    if " " in key:
        return source.count(key)
    return len(re.findall(rf"(?<![a-z0-9-]){re.escape(key)}(?![a-z0-9-])", source))


# Count how many related terms appear in text.
def count_related_term_hits(text: str, terms: List[str]) -> int:
    source = text.lower()
    unique_terms = {t.strip().lower() for t in terms if t and t.strip()}
    count = 0
    for term in unique_terms:
        if " " not in term and len(term) <= 4:
            if re.search(rf"\b{re.escape(term)}\b", source):
                count += 1
        elif term in source:
            count += 1
    return count


# Count only stronger, less-generic related-term hits.
def count_strong_related_term_hits(text: str, terms: List[str]) -> int:
    source = text.lower()
    unique_terms = {t.strip().lower() for t in terms if t and t.strip()}
    count = 0
    for term in unique_terms:
        if term in WEAK_RELATED_TERMS:
            continue
        if " " not in term and len(term) <= 4:
            if re.search(rf"(?<![a-z0-9-]){re.escape(term)}(?![a-z0-9-])", source):
                count += 1
        elif term in source:
            count += 1
    return count


# Check if text passes strict relevance gate for the keyword.
def is_relevant_text(text: str, keyword: str, terms: List[str]) -> bool:
    key = keyword.strip().lower()
    low = text.lower()
    keyword_hits = count_keyword_occurrences(text, keyword)
    if key == "ram":
        strong_memory_terms = [
            "random access memory",
            "dram",
            "sram",
            "ddr",
            "memory module",
            "main memory",
            "memory chip",
            "cache",
            "latency",
            "bandwidth",
            "virtual memory",
            "paging",
        ]
        off_topic_ram_terms = [
            "recover-anyone module",
            "human motion recovery",
            "3d human motion",
        ]
        has_memory_intent = any(term in low for term in strong_memory_terms)
        has_off_topic_ram = any(term in low for term in off_topic_ram_terms)
        if has_off_topic_ram:
            return False
        if not has_memory_intent:
            return False

    # Strict rule for phrase keywords: require direct phrase match.
    if " " in key:
        return keyword_hits >= 1

    # If no meaningful related terms are configured, avoid incidental mentions.
    if len({t for t in terms if t and t.strip()}) <= 1:
        return keyword_hits >= 2

    if has_exact_keyword(text, keyword):
        return True

    all_term_hits = count_related_term_hits(text, terms)
    strong_term_hits = count_strong_related_term_hits(text, terms)

    # Generic rule for all keywords:
    # - Short single-word keywords are ambiguous -> need stronger evidence.
    # - Multi-word keywords should have either phrase hit (handled above) or multiple strong related hits.
    key_is_short_single = (" " not in key and len(key) <= 4)
    if key_is_short_single:
        return strong_term_hits >= 2
    return strong_term_hits >= 1 or all_term_hits >= 2


# Compute keyword-focus score for ranking/pruning candidate chunks.
def relevance_score(text: str, keyword: str, terms: List[str]) -> int:
    low = text.lower()
    key = keyword.strip().lower()
    score = 0
    if has_exact_keyword(text, keyword):
        score += 6 if " " in key else 4

    unique_terms = {t.strip().lower() for t in terms if t and t.strip()}
    for term in unique_terms:
        if " " not in term and len(term) <= 4:
            matched = bool(re.search(rf"(?<![a-z0-9-]){re.escape(term)}(?![a-z0-9-])", low))
        else:
            matched = term in low
        if not matched:
            continue
        score += 1 if term in WEAK_RELATED_TERMS else 2
    return score


# Collect chunk rows from PageIndex trees by keyword matching node metadata.
def collect_pageindex_hits(keyword: str, chunk_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    terms = build_related_terms(keyword)
    hits: Dict[str, Dict[str, Any]] = {}
    for tree_file in TREES_DIR.glob("*_tree.json"):
        try:
            tree_data = json.loads(tree_file.read_text(encoding="utf-8"))
            filename = tree_data.get("doc_name", "")
            ranges: List[Tuple[int, int]] = []

            def walk(nodes: List[Dict[str, Any]]) -> None:
                for node in nodes:
                    node_text = " ".join(
                        [
                            str(node.get("title", "")),
                            str(node.get("summary", "")),
                            str(node.get("prefix_summary", "")),
                            str(node.get("text", "")),
                        ]
                    )
                    # Keep only explicitly relevant nodes by keyword/related-term hit.
                    if is_relevant_text(node_text, keyword, terms):
                        start = node.get("start_index")
                        end = node.get("end_index")
                        if isinstance(start, int) and isinstance(end, int):
                            ranges.append((start, end))
                    if isinstance(node.get("nodes"), list):
                        walk(node["nodes"])

            walk(tree_data.get("structure", []))
            for chunk in chunk_map.values():
                if chunk.get("filename") != filename:
                    continue
                page = int(chunk.get("page", 0))
                if any(start <= page <= end for start, end in ranges):
                    hits[chunk["id"]] = chunk
        except Exception:
            continue
    return list(hits.values())


# Collect semantically similar chunks from ChromaDB for a keyword query.
def collect_chroma_hits(keyword: str, max_results: int, chunk_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    collection = get_collection()
    terms = build_related_terms(keyword)
    result = collection.query(
        query_texts=[keyword],
        n_results=max_results,
        include=["distances"],
    )
    ids = result.get("ids", [[]])[0]
    distances = result.get("distances", [[]])[0]
    hits: List[Dict[str, Any]] = []
    for cid, dist in zip(ids, distances):
        if dist is None or dist >= SIMILARITY_THRESHOLD:
            continue
        row = chunk_map.get(cid)
        if row and is_relevant_text(str(row.get("text", "")), keyword, terms):
            hits.append(row)
    return hits


# Merge two hit lists and remove exact duplicates using chunk MD5 IDs.
def merge_deduplicate_chunks(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for row in a + b:
        merged[row["id"]] = row
    deduped_by_text: Dict[str, Dict[str, Any]] = {}
    for row in merged.values():
        text = str(row.get("text", "")).lower()
        # Normalize to reduce near-duplicate chunks from overlap windowing.
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        signature = text[:500]
        existing = deduped_by_text.get(signature)
        if existing is None:
            deduped_by_text[signature] = row
            continue
        # Keep the shorter chunk when signatures collide; it is usually less noisy.
        if len(str(row.get("text", ""))) < len(str(existing.get("text", ""))):
            deduped_by_text[signature] = row
    return list(deduped_by_text.values())


# Interleave chunks across source PDFs to avoid single-source dominance.
def diversify_chunks_by_source(chunks: List[Dict[str, Any]], limit: int, max_per_source: int = 4) -> List[Dict[str, Any]]:
    if limit <= 0 or not chunks:
        return []
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in chunks:
        src = str(row.get("filename", "unknown"))
        buckets.setdefault(src, []).append(row)

    for src in buckets:
        buckets[src] = buckets[src][:max_per_source]

    sources = sorted(buckets.keys())
    selected: List[Dict[str, Any]] = []
    while len(selected) < limit:
        progressed = False
        for src in sources:
            if not buckets[src]:
                continue
            selected.append(buckets[src].pop(0))
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return selected


# Build ChatIndex CTree from merged chunks and extract topic clusters.
def group_with_chatindex(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for ChatIndex grouping")
    tree = CTree(max_children=10, api_key=OPENAI_API_KEY, model="gpt-4o-mini")
    ordered_chunks: List[Dict[str, Any]] = []
    for i, chunk in enumerate(chunks, start=1):
        text = (
            f"[{chunk['filename']} p.{chunk['page']}] {chunk['text']}"
        )
        tree.add(
            [
                {"role": "user", "content": f"Chunk {i}: {text}"},
                {"role": "assistant", "content": f"Captured chunk {i} for topic grouping."},
            ]
        )
        ordered_chunks.append(chunk)
    try:
        tree.print_tree()
    except UnicodeEncodeError:
        # ChatIndex uses box-drawing characters that can fail on cp1252 consoles.
        pass
    tree.save(str(APP_DIR / "test_ctree.json"), save_conversation=True)

    clusters: List[Dict[str, Any]] = []

    # Extract cluster chunks using topic node ranges against user-message positions.
    def walk(node: TopicNode) -> None:
        if node.topic_name != "ROOT":
            cluster_chunks: List[Dict[str, Any]] = []
            for idx, chunk in enumerate(ordered_chunks):
                user_message_index = idx * 2
                if node.start_index <= user_message_index < node.end_index:
                    cluster_chunks.append(chunk)
            if cluster_chunks:
                clusters.append({"topic_name": node.topic_name, "chunks": cluster_chunks})
        for child in node.children:
            if isinstance(child, TopicNode):
                walk(child)

    walk(tree.root)
    # Merge duplicate/near-duplicate clusters by normalized topic name.
    grouped: Dict[str, Dict[str, Any]] = {}
    for cluster in clusters:
        topic = str(cluster.get("topic_name", "")).strip()
        norm_topic = re.sub(r"[^a-z0-9 ]+", " ", topic.lower())
        norm_topic = re.sub(r"\s+", " ", norm_topic).strip()
        if not norm_topic:
            norm_topic = "untitled"
        if norm_topic not in grouped:
            grouped[norm_topic] = {"topic_name": topic, "chunks": []}
        grouped[norm_topic]["chunks"].extend(cluster.get("chunks", []))

    # Remove duplicate chunks inside each cluster by chunk id.
    finalized: List[Dict[str, Any]] = []
    for g in grouped.values():
        unique_chunks: Dict[str, Dict[str, Any]] = {}
        for chunk in g["chunks"]:
            cid = str(chunk.get("id", ""))
            if cid and cid not in unique_chunks:
                unique_chunks[cid] = chunk
        if unique_chunks:
            finalized.append({"topic_name": g["topic_name"], "chunks": list(unique_chunks.values())})
    return finalized


# Count words in text for document metrics.
def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


# Return the first sentence of a section, used to guide document introduction synthesis.
def first_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    match = re.search(r"(.+?[.!?])(?:\s|$)", cleaned)
    return match.group(1).strip() if match else cleaned[:200].strip()


# Execute one GPT synthesis call with retry and shared semaphore.
async def synthesize_with_retry(
    client: OpenAI,
    semaphore: asyncio.Semaphore,
    system_prompt: str,
    user_prompt: str,
) -> str:
    async with semaphore:
        # Run sync OpenAI call in thread and retry once on failure.
        for attempt in range(2):
            try:
                response = await asyncio.to_thread(
                    client.chat.completions.create,
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return response.choices[0].message.content or ""
            except Exception:
                if attempt == 0:
                    await asyncio.sleep(5)
                    continue
                raise


        return ""


# Call GPT-4o once per cluster to synthesize an expert-quality section.
async def synthesize_one_cluster(client: OpenAI, semaphore: asyncio.Semaphore, cluster: Dict[str, Any]) -> str:
    cluster_topic = cluster["topic_name"]
    combined_chunk_text = "\n\n".join(
        [f"- [{c['filename']} p.{c['page']}] {c['text']}" for c in cluster["chunks"]]
    )
    user_prompt = f"""Topic section: {cluster_topic}

Here are all the raw extracted chunks about this topic:

{combined_chunk_text}

Write a definitive, expert-level section about "{cluster_topic}"
covering all unique information from the chunks above.
Do not repeat any fact twice. Do not mention sources.
Write 400-600 words of flowing professional prose."""
    return await synthesize_with_retry(client, semaphore, EXPERT_SYSTEM_PROMPT, user_prompt)


# Generate synthesized sections concurrently with max 5 in-flight requests.
async def synthesize_clusters(keyword: str, clusters: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for GPT synthesis")
    client = OpenAI(api_key=OPENAI_API_KEY)
    semaphore = asyncio.Semaphore(5)
    # Prefer bigger, less-duplicated clusters first.
    clusters_sorted = sorted(clusters, key=lambda c: len(c.get("chunks", [])), reverse=True)
    limited_clusters = clusters_sorted[:5]
    tasks = [synthesize_one_cluster(client, semaphore, c) for c in limited_clusters]
    texts = await asyncio.gather(*tasks)
    sections: List[Dict[str, Any]] = []
    for i, (cluster, text) in enumerate(zip(limited_clusters, texts), start=1):
        print(f"Generating section {i} of {len(limited_clusters)}: {cluster['topic_name']}")
        sections.append({"topic_name": cluster["topic_name"], "content": text, "chunks": cluster["chunks"]})

    section_title_and_first = "\n".join(
        [
            f"- {section['topic_name']}: {first_sentence(section['content'])}"
            for section in sections
            if section.get("content")
        ]
    )
    section_titles = "\n".join([f"- {section['topic_name']}" for section in sections])

    intro_user_prompt = f"""You are writing the introduction to a
comprehensive guide about "{keyword}".

Here are all the sections that follow in the document:
{section_title_and_first}

Write a compelling 200-300 word introduction that:
1. Defines the topic clearly
2. Explains why it matters
3. Previews what the document covers
4. Reads like the opening of a high-quality technical guide
Do not use bullet points. Write flowing prose."""
    introduction = await synthesize_with_retry(client, semaphore, EXPERT_SYSTEM_PROMPT, intro_user_prompt)

    conclusion_user_prompt = f"""You are writing the conclusion to a
comprehensive guide about "{keyword}".

The document covered these topics:
{section_titles}

Write a strong 150-200 word conclusion that:
1. Summarizes the key insights
2. Connects the topics together
3. Ends with a forward-looking statement
Do not repeat facts verbatim. Write flowing prose."""
    conclusion = await synthesize_with_retry(client, semaphore, EXPERT_SYSTEM_PROMPT, conclusion_user_prompt)

    total_words = count_words(introduction) + count_words(conclusion)
    total_words += sum(count_words(section["content"]) for section in sections)
    return {
        "introduction": introduction,
        "sections": sections,
        "conclusion": conclusion,
        "total_words": total_words,
    }


# Build final PDF with cover, synthesized sections, and sources page.
def build_output_pdf(
    keyword: str,
    introduction: str,
    sections: List[Dict[str, Any]],
    conclusion: str,
    total_words: int,
) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{keyword}_output.pdf"
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "GuideTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=28,
        spaceAfter=14,
    )
    subtitle_style = ParagraphStyle(
        "GuideSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        spaceAfter=8,
    )
    section_title_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "GuideBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=11,
        leading=16,
        spaceAfter=10,
    )
    story: List[Any] = []

    source_files = sorted({c["filename"] for s in sections for c in s["chunks"]})
    chunk_count_by_source: Dict[str, int] = {}
    for section in sections:
        for chunk in section["chunks"]:
            src = str(chunk["filename"])
            chunk_count_by_source[src] = chunk_count_by_source.get(src, 0) + 1
    cover = [
        Paragraph(f"A Comprehensive Guide to {keyword}", title_style),
        Spacer(1, 16),
        Paragraph(f"Synthesized from {len(source_files)} sources", subtitle_style),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", subtitle_style),
        Paragraph(f"Total word count: {total_words}", subtitle_style),
        PageBreak(),
    ]
    story.extend(cover)

    # Page 2: introduction.
    story.append(Paragraph("Introduction", section_title_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(introduction, body_style))
    story.append(PageBreak())

    # One section per page.
    for section in sections:
        story.append(Paragraph(section["topic_name"], section_title_style))
        story.append(Spacer(1, 8))
        story.append(Paragraph(section["content"], body_style))
        story.append(PageBreak())

    # Final page before sources: conclusion.
    story.append(Paragraph("Conclusion", section_title_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(conclusion, body_style))
    story.append(PageBreak())

    # Sources page with chunk contribution counts.
    story.append(Paragraph("Source Documents", section_title_style))
    for src in source_files:
        story.append(Paragraph(f"- {src} ({chunk_count_by_source.get(src, 0)} chunks)", body_style))

    doc = SimpleDocTemplate(str(output_path), pagesize=A4)
    doc.build(story)
    return output_path


# Execute search and grouping pipeline for a keyword.
def run_search_and_group(keyword: str, max_results: int) -> Tuple[List[Dict[str, Any]], int]:
    chunk_map = load_chunk_store()
    terms = build_related_terms(keyword)
    pageindex_hits = collect_pageindex_hits(keyword, chunk_map)
    chroma_hits = collect_chroma_hits(keyword, max_results, chunk_map)
    merged = merge_deduplicate_chunks(pageindex_hits, chroma_hits)
    relevant = [row for row in merged if is_relevant_text(str(row.get("text", "")), keyword, terms)]
    key = keyword.strip().lower()
    min_score = 7 if " " in key else (6 if len(key) <= 4 else 5)
    scored = []
    for row in relevant:
        score = relevance_score(str(row.get("text", "")), keyword, terms)
        if score >= min_score:
            scored.append((score, row))
    relevant = [row for score, row in sorted(scored, key=lambda x: x[0], reverse=True)]
    if not relevant:
        return [], 0
    # Keep ChatIndex runtime bounded: each chunk can trigger extra LLM work.
    # Prioritize semantically strong hits first, then fill from PageIndex hits.
    chroma_ids = {row["id"] for row in chroma_hits}
    merged_sorted = sorted(relevant, key=lambda row: (row["id"] not in chroma_ids, row["filename"], row["page"]))
    grouping_limit = max(6, min(len(merged_sorted), max_results // 2))
    limited = diversify_chunks_by_source(merged_sorted, grouping_limit, max_per_source=4)
    print(
        f"[search] keyword='{keyword}' pageindex_hits={len(pageindex_hits)} "
        f"chroma_hits={len(chroma_hits)} merged={len(merged)} relevant={len(relevant)} grouped={len(limited)} "
        f"grouped_sources={len({r.get('filename') for r in limited})}"
    )
    return group_with_chatindex(limited), len(relevant)


class IndexRequest(BaseModel):
    pdf_folder: str = Field(default=str(PDF_DIR))


class GenerateRequest(BaseModel):
    keyword: str
    max_results: int = Field(default=MAX_RESULTS)


# POST /index endpoint to run one incremental indexing pass.
@app.post("/index")
def index_endpoint(body: IndexRequest):
    folder = Path(body.pdf_folder).resolve()
    if not folder.exists():
        raise HTTPException(status_code=400, detail=f"Folder not found: {folder}")
    return run_indexing(folder)


# POST /generate endpoint to run search+group+synthesis+PDF generation.
@app.post("/generate")
def generate_endpoint(body: GenerateRequest):
    ensure_paths()
    clusters, relevant_count = run_search_and_group(body.keyword, body.max_results)
    if relevant_count < 3:
        return {
            "status": "not_found",
            "message": (
                f"No relevant content found for keyword '{body.keyword}'. "
                "Try a keyword that matches your indexed PDFs."
            ),
            "indexed_pdfs": len(load_indexed_files()),
            "relevant_chunks_found": relevant_count,
        }
    synthesis = asyncio.run(synthesize_clusters(body.keyword, clusters))
    sections = synthesis["sections"]
    output = build_output_pdf(
        body.keyword,
        synthesis["introduction"],
        sections,
        synthesis["conclusion"],
        synthesis["total_words"],
    )
    source_files = sorted({c["filename"] for s in sections for c in s["chunks"]})
    return {
        "status": "done",
        "filename": output.name,
        "total_sources": len(source_files),
        "total_sections": len(sections),
        "total_words": synthesis["total_words"],
        "keyword": body.keyword,
    }


# GET /download/{filename} endpoint to serve generated PDFs.
@app.get("/download/{filename}")
def download_endpoint(filename: str):
    target = OUTPUT_DIR / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(target), media_type="application/pdf", filename=filename)


if __name__ == "__main__":
    import uvicorn

    ensure_paths()
    uvicorn.run(app, host="0.0.0.0", port=8000)
