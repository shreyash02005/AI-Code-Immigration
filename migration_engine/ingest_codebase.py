"""
Legacy Codebase Ingestion & Semantic Search
============================================
Ingests Java 8 (.java) and C++ (.cpp) source files from a local repository,
chunks them along language-syntax boundaries, embeds them with a local
HuggingFace model, and stores the result in a persistent FAISS index.

Dependencies (install once):
    pip install langchain langchain-community faiss-cpu \
                sentence-transformers tiktoken tree-sitter \
                tree-sitter-languages
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

# ── LangChain loaders / splitters ─────────────────────────────────────────────
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.language import LanguageParser
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

# ── Embeddings & vector store ──────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# ── Typing ─────────────────────────────────────────────────────────────────────
from langchain_core.documents import Document

# ══════════════════════════════════════════════════════════════════════════════
# 1.  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_REPO_PATH   = "./repo"          # root of the local repository to scan
DEFAULT_INDEX_DIR   = "./faiss_index"   # where the FAISS index is persisted
EMBEDDING_MODEL     = "models/embedding-001"

# Chunking parameters (tweak to taste)
CHUNK_SIZE          = 1_000            # characters per chunk
CHUNK_OVERLAP       = 150             # overlap to preserve context across chunks

# ══════════════════════════════════════════════════════════════════════════════
# 2.  LOADING  –  GenericLoader + LanguageParser
# ══════════════════════════════════════════════════════════════════════════════

def load_source_files(repo_path: str) -> list[Document]:
    """
    Walk *repo_path* recursively and parse every .java and .cpp file.

    GenericLoader delegates the actual parsing to LanguageParser, which uses
    tree-sitter under the hood to extract top-level constructs (classes,
    functions, …) as individual Documents with rich metadata.
    """
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path not found: {root}")

    all_docs: list[Document] = []

    # ── Java ──────────────────────────────────────────────────────────────────
    print("  Loading .java files …")
    java_loader = GenericLoader.from_filesystem(
        str(root),
        glob="**/*.java",               # recurse into all subdirectories
        suffixes=[".java"],
        parser=LanguageParser(
            language=Language.JAVA,
            parser_threshold=0,         # parse even tiny files
        ),
    )
    java_docs = java_loader.load()
    print(f"    → {len(java_docs):,} Java document(s) loaded")
    all_docs.extend(java_docs)

    # ── C++ ───────────────────────────────────────────────────────────────────
    print("  Loading .cpp files …")
    cpp_loader = GenericLoader.from_filesystem(
        str(root),
        glob="**/*.cpp",
        suffixes=[".cpp"],
        parser=LanguageParser(
            language=Language.CPP,
            parser_threshold=0,
        ),
    )
    cpp_docs = cpp_loader.load()
    print(f"    → {len(cpp_docs):,} C++ document(s) loaded")
    all_docs.extend(cpp_docs)

    if not all_docs:
        print("  ⚠  No source files found. Check the repo path and file extensions.")

    return all_docs


# ══════════════════════════════════════════════════════════════════════════════
# 3.  CHUNKING  –  RecursiveCharacterTextSplitter.from_language
# ══════════════════════════════════════════════════════════════════════════════

def _split_by_language(
    docs: list[Document],
    language: Language,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split a homogeneous list of docs using language-aware separators."""
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=language,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def chunk_documents(
    docs: list[Document],
    chunk_size: int   = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """
    Partition documents by language tag (set by LanguageParser) and chunk each
    group with its own syntax-aware splitter so separator lists match the
    source grammar (class bodies, method declarations, braces, etc.).
    """
    java_docs = [d for d in docs if _is_language(d, "java")]
    cpp_docs  = [d for d in docs if _is_language(d, "cpp")]
    other     = [d for d in docs if not _is_language(d, "java") and not _is_language(d, "cpp")]

    chunks: list[Document] = []

    if java_docs:
        java_chunks = _split_by_language(java_docs, Language.JAVA, chunk_size, chunk_overlap)
        print(f"    Java  : {len(java_docs):>5} doc(s) → {len(java_chunks):>6} chunk(s)")
        chunks.extend(java_chunks)

    if cpp_docs:
        cpp_chunks = _split_by_language(cpp_docs, Language.CPP, chunk_size, chunk_overlap)
        print(f"    C++   : {len(cpp_docs):>5} doc(s) → {len(cpp_chunks):>6} chunk(s)")
        chunks.extend(cpp_chunks)

    if other:
        # Fallback: plain recursive split for any unexpected file types
        fallback = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        other_chunks = fallback.split_documents(other)
        print(f"    Other : {len(other):>5} doc(s) → {len(other_chunks):>6} chunk(s)")
        chunks.extend(other_chunks)

    return chunks


def _is_language(doc: Document, lang: str) -> bool:
    """Check the 'language' key that LanguageParser injects into metadata."""
    return doc.metadata.get("language", "").lower() == lang.lower()


# ══════════════════════════════════════════════════════════════════════════════
# 4.  EMBEDDINGS  –  HuggingFaceEmbeddings (fully local, no API key needed)
# ══════════════════════════════════════════════════════════════════════════════

def build_embeddings(model_name: str = EMBEDDING_MODEL) -> GoogleGenerativeAIEmbeddings:
    """Load Google Gemini embeddings."""
    print(f"  Loading embedding model: {model_name}")
    embeddings = GoogleGenerativeAIEmbeddings(model=model_name)
    return embeddings


# ══════════════════════════════════════════════════════════════════════════════
# 5.  FAISS INDEX  –  build, persist, reload
# ══════════════════════════════════════════════════════════════════════════════

def build_and_save_index(
    chunks: list[Document],
    embeddings: GoogleGenerativeAIEmbeddings,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> FAISS:
    """Embed all chunks and save the resulting FAISS index to disk."""
    print(f"  Embedding {len(chunks):,} chunks and building FAISS index …")
    db = FAISS.from_documents(chunks, embeddings)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    db.save_local(index_dir)
    print(f"  ✓ Index saved → {Path(index_dir).resolve()}")
    return db


def load_index(
    index_dir: str,
    embeddings: GoogleGenerativeAIEmbeddings,
) -> FAISS:
    """Reload a previously persisted FAISS index from disk."""
    print(f"  Loading existing FAISS index from {index_dir} …")
    db = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,   # safe: we wrote this index ourselves
    )
    print(f"  ✓ Index loaded ({db.index.ntotal:,} vectors)")
    return db


# ══════════════════════════════════════════════════════════════════════════════
# 6.  SEARCH  –  similarity retrieval with pretty output
# ══════════════════════════════════════════════════════════════════════════════

def search(
    db: FAISS,
    query: str,
    top_k: int = 5,
    score_threshold: float = 0.0,
) -> list[tuple[Document, float]]:
    """
    Return the top-k most similar chunks for *query*.

    Uses FAISS's similarity_search_with_relevance_scores which converts
    L2 distance to a [0, 1] relevance score (higher = more similar).
    """
    results = db.similarity_search_with_relevance_scores(query, k=top_k)
    # Optionally filter low-confidence results
    if score_threshold > 0.0:
        results = [(doc, score) for doc, score in results if score >= score_threshold]
    return results


def pretty_print_results(results: list[tuple[Document, float]], query: str) -> None:
    divider = "─" * 72
    print(f"\n{'═' * 72}")
    print(f"  Query: {query!r}")
    print(f"{'═' * 72}")

    if not results:
        print("  No results found.")
        return

    for rank, (doc, score) in enumerate(results, start=1):
        meta  = doc.metadata
        src   = meta.get("source", "unknown")
        lang  = meta.get("language", "?")
        start = meta.get("start_index", "?")

        print(f"\n  [{rank}]  score={score:.4f}  |  {lang.upper()}  |  {src}  (offset {start})")
        print(divider)
        # Show at most 20 lines of the chunk
        preview_lines = doc.page_content.splitlines()[:20]
        indented = textwrap.indent("\n".join(preview_lines), "    ")
        print(indented)
        if len(doc.page_content.splitlines()) > 20:
            print("    … (truncated)")

    print(f"\n{'═' * 72}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  INTERACTIVE SEARCH LOOP
# ══════════════════════════════════════════════════════════════════════════════

def interactive_search(db: FAISS) -> None:
    """Simple REPL for ad-hoc semantic searches against the index."""
    print("\nEntering interactive search mode.  Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            query = input("Search query > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        results = search(db, query, top_k=5)
        pretty_print_results(results, query)


# ══════════════════════════════════════════════════════════════════════════════
# 8.  PIPELINE ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════════

def run_ingestion(repo_path: str, index_dir: str) -> FAISS:
    """Full ingest pipeline: load → chunk → embed → index → save."""
    print("\n" + "=" * 72)
    print("  STEP 1 / 4  –  Loading source files")
    print("=" * 72)
    docs = load_source_files(repo_path)

    print("\n" + "=" * 72)
    print("  STEP 2 / 4  –  Chunking documents")
    print("=" * 72)
    chunks = chunk_documents(docs)
    print(f"  Total chunks produced: {len(chunks):,}")

    if not chunks:
        print("\n  Nothing to index. Aborting.")
        sys.exit(1)

    print("\n" + "=" * 72)
    print("  STEP 3 / 4  –  Building embeddings")
    print("=" * 72)
    embeddings = build_embeddings()

    print("\n" + "=" * 72)
    print("  STEP 4 / 4  –  Building & saving FAISS index")
    print("=" * 72)
    db = build_and_save_index(chunks, embeddings, index_dir)

    print("\n  ✓ Ingestion complete!\n")
    return db


def run_search_only(index_dir: str) -> FAISS:
    """Load an existing index and drop into the search REPL."""
    embeddings = build_embeddings()
    db = load_index(index_dir, embeddings)
    return db


# ══════════════════════════════════════════════════════════════════════════════
# 9.  CLI ENTRY-POINT
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a legacy Java/C++ codebase into a FAISS vector index.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          # First run: ingest a repository and then search
          python ingest_codebase.py --repo ./my_repo --index ./faiss_index

          # Subsequent runs: skip re-ingestion, load existing index
          python ingest_codebase.py --search-only --index ./faiss_index

          # One-shot programmatic query (no interactive REPL)
          python ingest_codebase.py --search-only --query "singleton pattern"
        """),
    )
    parser.add_argument(
        "--repo", default=DEFAULT_REPO_PATH,
        help=f"Root path of the local repository (default: {DEFAULT_REPO_PATH})",
    )
    parser.add_argument(
        "--index", default=DEFAULT_INDEX_DIR,
        help=f"Directory for the FAISS index (default: {DEFAULT_INDEX_DIR})",
    )
    parser.add_argument(
        "--search-only", action="store_true",
        help="Skip ingestion and load an existing index directly",
    )
    parser.add_argument(
        "--query", default=None,
        help="Run a single search query and exit (skips interactive loop)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.search_only:
        if not Path(args.index).exists():
            print(f"  ERROR: Index directory not found: {args.index}", file=sys.stderr)
            sys.exit(1)
        db = run_search_only(args.index)
    else:
        db = run_ingestion(args.repo, args.index)

    # ── Search phase ──────────────────────────────────────────────────────────
    if args.query:
        # Non-interactive single query
        results = search(db, args.query, top_k=5)
        pretty_print_results(results, args.query)
    else:
        # Demo queries to verify the index, then enter REPL
        demo_queries = [
            "singleton design pattern",
            "memory allocation and pointer arithmetic",
            "exception handling try catch",
        ]
        print("\n── Running demo queries to verify the index ──")
        for q in demo_queries:
            results = search(db, q, top_k=3)
            pretty_print_results(results, q)

        interactive_search(db)


if __name__ == "__main__":
    main()