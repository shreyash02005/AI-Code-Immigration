"""
Legacy-to-Modern Migration Chain
=================================
Converts legacy Java 8 and old-style C++ files into modern equivalents
using a locally-hosted StarCoder2 model wired into a LangChain pipeline.

Architecture overview:
  File path
    │
    ▼
  RulesetRouter          ← determines language + injects modernisation rules
    │
    ▼
  MigrationPromptBuilder ← assembles the PromptTemplate with all variables
    │
    ▼
  StarCoder2 (local HF)  ← generates the migrated source code
    │
    ▼
  OutputStripper         ← removes any stray markdown / commentary
    │
    ▼
  MigrationResult        ← typed dataclass returned to the caller

Dependencies:
    pip install langchain langchain-community langchain-huggingface \
                transformers accelerate bitsandbytes faiss-cpu \
                sentence-transformers torch
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional

# ── LangChain core ────────────────────────────────────────────────────────────
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

# ── Google Gemini Wrapper ─────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

# ══════════════════════════════════════════════════════════════════════════════
# 1. LANGUAGE ENUM & RULESETS
# ══════════════════════════════════════════════════════════════════════════════

class Language(Enum):
    CPP  = auto()
    JAVA = auto()


# ── C++ modernisation rules (C++11 → C++23 idioms) ────────────────────────────
CPP_RULESET: list[str] = [
    # Memory safety
    "RAII-01 : NEVER use raw 'new' or 'delete'. Replace every heap allocation "
    "with std::make_unique<T>() or std::make_shared<T>() and store the result "
    "in std::unique_ptr<T> or std::shared_ptr<T> respectively.",

    "RAII-02 : If a class currently manages a raw pointer in its destructor, "
    "replace the raw member with the appropriate smart-pointer and delete the "
    "destructor body (Rule of Zero).",

    # Null safety
    "NULL-01 : Replace every occurrence of NULL or 0 used as a pointer sentinel "
    "with nullptr. Update all pointer comparisons accordingly.",

    # Containers
    "CONT-01 : Replace C-style arrays (int arr[N]) with std::array<int, N> for "
    "fixed-size data and std::vector<T> for dynamic collections. Remove manual "
    "size tracking variables where the container's .size() suffices.",

    "CONT-02 : Replace pointer-arithmetic iteration (ptr++, ptr + n) over "
    "contiguous buffers with iterators or std::span<T>.",

    # Loops
    "LOOP-01 : Replace index-based for-loops that iterate over an entire "
    "container with range-based for-loops: 'for (const auto& elem : container)'.",

    "LOOP-02 : Use 'const auto&' for read-only loop variables and 'auto&' only "
    "when mutation is required. Never use raw-type copies for non-trivial types.",

    # Miscellaneous modern idioms
    "MISC-01 : Replace 'typedef' with 'using' type aliases.",
    "MISC-02 : Mark overriding virtual methods with 'override'. Remove redundant "
    "'virtual' keyword on derived-class overrides.",
    "MISC-03 : Use 'auto' for local variables where the type is obvious from the "
    "right-hand side (e.g. iterator declarations, factory returns).",
]

# ── Java modernisation rules (Java 8 → Java 21 idioms) ───────────────────────
JAVA_RULESET: list[str] = [
    # Data classes
    "RECORD-01 : Convert every class that is a pure DTO (only private final "
    "fields, a canonical constructor, getters, equals/hashCode/toString) into a "
    "Java record. Records are declared as: "
    "'public record Foo(Type field1, Type field2) {}'.",

    "RECORD-02 : If the DTO implements a marker interface (Serializable, etc.) "
    "carry the 'implements' clause onto the record declaration.",

    # Stream API
    "STREAM-01 : Replace imperative for/while loops that build, filter, or "
    "transform collections with Stream API pipelines: "
    "collection.stream().filter(...).map(...).collect(Collectors.toList()).",

    "STREAM-02 : Use Collectors.toUnmodifiableList() / toUnmodifiableMap() "
    "instead of Collections.unmodifiableList(new ArrayList<>(...)).",

    "STREAM-03 : Replace manual null-checks inside loops with "
    "stream().filter(Objects::nonNull) before further operations.",

    # Switch expressions
    "SWITCH-01 : Replace every switch-statement that assigns a value or returns "
    "a result with a switch-expression using arrow-case syntax: "
    "'return switch (x) { case A -> ...; case B -> ...; default -> ...; }'.",

    "SWITCH-02 : Ensure all switch-expressions are exhaustive. Add a 'default' "
    "branch only when the type is not a sealed type or enum; for enums and sealed "
    "types, list every case explicitly and omit 'default'.",

    # Optional / null safety
    "OPT-01 : Replace methods that return null to signal 'no value' with "
    "Optional<T>. Change the return type and wrap present values with "
    "Optional.of(value) or Optional.ofNullable(value); absent values return "
    "Optional.empty().",

    "OPT-02 : Replace null-check call sites (if (x != null)) with "
    "optional.ifPresent(...), optional.map(...), or optional.orElse(...) chains.",

    # Miscellaneous modern idioms
    "MISC-01 : Replace anonymous Runnable / Comparator / functional-interface "
    "implementations with lambda expressions or method references.",
    "MISC-02 : Use 'var' for local variables where the inferred type is clear "
    "from the right-hand side.",
    "MISC-03 : Replace raw types (List, Map) with properly typed generics.",
]

# Extension → Language mapping
_EXT_MAP: dict[str, Language] = {
    ".cpp": Language.CPP,
    ".cc":  Language.CPP,
    ".cxx": Language.CPP,
    ".c":   Language.CPP,   # treat as C++ for modernisation purposes
    ".java": Language.JAVA,
}


# ══════════════════════════════════════════════════════════════════════════════
# 2. ROUTING FUNCTION  (requirement §3)
# ══════════════════════════════════════════════════════════════════════════════

def route_language(file_path: str | Path) -> tuple[Language, list[str]]:
    """
    Inspect the file extension and return (Language, ruleset).

    Raises
    ------
    ValueError
        If the extension is not recognised as Java or C++.
    """
    ext = Path(file_path).suffix.lower()
    lang = _EXT_MAP.get(ext)
    if lang is None:
        raise ValueError(
            f"Unsupported extension '{ext}'. "
            f"Supported: {', '.join(_EXT_MAP.keys())}"
        )
    ruleset = CPP_RULESET if lang is Language.CPP else JAVA_RULESET
    return lang, ruleset


def format_ruleset(rules: list[str]) -> str:
    """Render the rule list as a numbered block for prompt injection."""
    return "\n".join(f"  {i+1}. {rule}" for i, rule in enumerate(rules))


# ══════════════════════════════════════════════════════════════════════════════
# 3. PROMPT TEMPLATE  (requirement §2 & §4)
# ══════════════════════════════════════════════════════════════════════════════

# The template accepts three dynamic variables:
#   {legacy_code}      – raw source of the file to migrate
#   {faiss_context}    – top-k retrieved chunks from the FAISS vector store
#   {ruleset}          – the language-specific numbered rule block
#
# Hard constraints are baked into the template text itself so they are always
# present regardless of caller-supplied values.

_PROMPT_TEMPLATE_STR = """\
You are an expert code migration engine. Your task is to modernise the legacy \
source code provided below. You MUST follow every rule in the RULESET exactly.

════════════════════════════════════════════════════════════════════════════════
ABSOLUTE CONSTRAINTS  (these override everything else)
════════════════════════════════════════════════════════════════════════════════
CONSTRAINT-1 ▸ PRESERVE SIGNATURES
  Do NOT change any public API: public method names, parameter types, parameter
  order, return types, class names, and namespace/package declarations must
  remain byte-for-byte identical to the original. Only implementation bodies
  and private internals may be modernised.

CONSTRAINT-2 ▸ RAW CODE OUTPUT ONLY
  Output ONLY the modernised source code. Do NOT include:
    • Markdown fences (``` or ~~~)
    • Language tags (```cpp, ```java, etc.)
    • Explanatory prose, comments about what you changed, or any conversational
      text before or after the code.
  The very first character of your response must be the first character of the
  migrated source file (e.g. '#include', 'package', 'import', or a comment that
  was already present in the original).

CONSTRAINT-3 ▸ COMPLETENESS
  Emit the FULL migrated file. Never truncate, summarise, or use placeholders
  such as '// ... rest unchanged'.

════════════════════════════════════════════════════════════════════════════════
RETRIEVED CONTEXT  (similar modernised patterns from the codebase index)
════════════════════════════════════════════════════════════════════════════════
{faiss_context}

════════════════════════════════════════════════════════════════════════════════
MODERNISATION RULESET
════════════════════════════════════════════════════════════════════════════════
{ruleset}

════════════════════════════════════════════════════════════════════════════════
LEGACY SOURCE CODE TO MIGRATE
════════════════════════════════════════════════════════════════════════════════
{legacy_code}

════════════════════════════════════════════════════════════════════════════════
MODERNISED SOURCE CODE (raw output only – no markdown, no commentary):
════════════════════════════════════════════════════════════════════════════════
"""

MIGRATION_PROMPT = PromptTemplate(
    input_variables=["legacy_code", "faiss_context", "ruleset"],
    template=_PROMPT_TEMPLATE_STR,
)


# ══════════════════════════════════════════════════════════════════════════════
# 4. OUTPUT STRIPPER  (requirement §4 – belt-and-suspenders enforcement)
# ══════════════════════════════════════════════════════════════════════════════

# Regex patterns that should NEVER appear in raw migrated source
_MARKDOWN_FENCE   = re.compile(r"```[\w]*\n?|~~~[\w]*\n?", re.MULTILINE)
_PROSE_PREFIX     = re.compile(
    r"^(Here is|Here's|Below is|The modernised|The migrated|Sure[,!]?|"
    r"Certainly[,!]?|Of course[,!]?).*?\n",
    re.IGNORECASE | re.MULTILINE,
)


def strip_markdown_and_prose(raw: str) -> str:
    """
    Post-process the LLM output to guarantee raw code only.

    1. Remove any markdown fence lines (``` / ~~~).
    2. Remove leading conversational sentences if the model ignores the prompt.
    3. Strip trailing whitespace.
    """
    text = _MARKDOWN_FENCE.sub("", raw)
    text = _PROSE_PREFIX.sub("", text, count=1)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# 5. GOOGLE GEMINI ENTRY  (requirement §1)
# ══════════════════════════════════════════════════════════════════════════════

def build_starcoder2_llm(
    model_id: str = "gemini-2.5-flash",
    **kwargs
) -> ChatGoogleGenerativeAI:
    """Load Google Gemini and wrap it in a LangChain Interface."""
    print(f"[Gemini] Loading '{model_id}' …")
    return ChatGoogleGenerativeAI(model=model_id, temperature=0.1)


# ══════════════════════════════════════════════════════════════════════════════
# 6. MIGRATION CHAIN ASSEMBLY
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MigrationResult:
    """Typed return value from run_migration_chain()."""
    file_path:       Path
    language:        Language
    migrated_code:   str
    applied_ruleset: list[str]
    faiss_context:   str
    prompt_rendered: str          # the exact prompt sent to the LLM (for audit)


def build_migration_chain(llm: ChatGoogleGenerativeAI):
    """
    Assemble the LCEL (LangChain Expression Language) migration chain.

    Chain topology:
        RunnablePassthrough (passthrough the full input dict)
            │
            ▼
        MIGRATION_PROMPT  (PromptTemplate → renders the prompt string)
            │
            ▼
        llm               (StarCoder2 → generates migrated code)
            │
            ▼
        StrOutputParser   (extracts the string from the LLM response object)
            │
            ▼
        RunnableLambda    (strip_markdown_and_prose → clean raw code)
    """
    chain = (
        RunnablePassthrough()           # passes {"legacy_code", "faiss_context", "ruleset"}
        | MIGRATION_PROMPT              # renders the full prompt
        | llm                           # calls StarCoder2
        | StrOutputParser()             # extracts plain string
        | RunnableLambda(strip_markdown_and_prose)  # sanitises output
    )
    return chain


def run_migration_chain(
    file_path: str | Path,
    legacy_code: str,
    llm: ChatGoogleGenerativeAI,
    faiss_context: str = "(no retrieved context)",
) -> MigrationResult:
    """
    Full pipeline entry-point: route → prompt → generate → clean → return.

    Parameters
    ----------
    file_path : str | Path
        Path to the source file. Used ONLY for extension-based routing.
    legacy_code : str
        Raw contents of the file to migrate.
    llm : ChatGoogleGenerativeAI
        Initialised StarCoder2 pipeline (from build_starcoder2_llm()).
    faiss_context : str
        Pre-retrieved FAISS context string. Pass the joined page_content
        of top-k Document objects from your FAISS retriever.

    Returns
    -------
    MigrationResult
        Dataclass containing the migrated code, the rendered prompt, and
        all metadata for auditing / downstream persistence.
    """
    path = Path(file_path)

    # ── 1. Route: determine language and inject ruleset ────────────────────────
    language, rules = route_language(path)
    lang_label = language.name
    ruleset_str = format_ruleset(rules)

    print(f"[MigrationChain] File     : {path.name}")
    print(f"[MigrationChain] Language : {lang_label}")
    print(f"[MigrationChain] Rules    : {len(rules)} injected")
    print(f"[MigrationChain] Context  : {len(faiss_context)} chars from FAISS")
    print(f"[MigrationChain] Running chain …\n")

    # ── 2. Render prompt (captured for audit) ─────────────────────────────────
    prompt_rendered = MIGRATION_PROMPT.format(
        legacy_code=legacy_code,
        faiss_context=faiss_context,
        ruleset=ruleset_str,
    )

    # ── 3. Invoke the LCEL chain ───────────────────────────────────────────────
    chain = build_migration_chain(llm)
    migrated_code: str = chain.invoke({
        "legacy_code":   legacy_code,
        "faiss_context": faiss_context,
        "ruleset":       ruleset_str,
    })

    print("[MigrationChain] ✓ Generation complete.\n")

    return MigrationResult(
        file_path       = path,
        language        = language,
        migrated_code   = migrated_code,
        applied_ruleset = rules,
        faiss_context   = faiss_context,
        prompt_rendered = prompt_rendered,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 7. FAISS CONTEXT HELPER  (ties this chain to the ingestion script)
# ══════════════════════════════════════════════════════════════════════════════

def retrieve_faiss_context(
    query: str,
    faiss_db,                   # FAISS instance from langchain_community.vectorstores
    top_k: int = 4,
    separator: str = "\n\n--- retrieved snippet ---\n\n",
) -> str:
    """
    Query the FAISS vector store produced by ingest_codebase.py and format
    the top-k results as a single string for prompt injection.

    Usage
    -----
        from langchain_community.vectorstores import FAISS
        from langchain_community.embeddings import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.load_local("./faiss_index", embeddings, allow_dangerous_deserialization=True)

        context = retrieve_faiss_context(legacy_code, db, top_k=4)
    """
    docs = faiss_db.similarity_search(query, k=top_k)
    if not docs:
        return "(no relevant context retrieved)"
    return separator.join(doc.page_content for doc in docs)


# ══════════════════════════════════════════════════════════════════════════════
# 8. BATCH MIGRATION UTILITY
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BatchMigrationReport:
    succeeded: list[MigrationResult] = field(default_factory=list)
    failed:    list[tuple[Path, Exception]] = field(default_factory=list)

    @property
    def success_count(self) -> int:
        return len(self.succeeded)

    @property
    def failure_count(self) -> int:
        return len(self.failed)


def migrate_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    llm: ChatGoogleGenerativeAI,
    faiss_db=None,
    file_globs: tuple[str, ...] = ("**/*.java", "**/*.cpp", "**/*.cc", "**/*.cxx"),
    dry_run: bool = False,
) -> BatchMigrationReport:
    """
    Walk *source_dir*, migrate every matching file, and write results to
    *output_dir* preserving the relative directory structure.

    Parameters
    ----------
    source_dir  : Root of the legacy codebase.
    output_dir  : Destination for migrated files.
    llm         : Initialised StarCoder2 pipeline.
    faiss_db    : Optional FAISS instance; if None, no context is retrieved.
    file_globs  : Glob patterns to collect. Defaults to Java + C++ variants.
    dry_run     : If True, print what would be done without writing any files.
    """
    source_root = Path(source_dir).resolve()
    output_root = Path(output_dir).resolve()
    report = BatchMigrationReport()

    source_files: list[Path] = []
    for glob in file_globs:
        source_files.extend(source_root.glob(glob))
    source_files = sorted(set(source_files))

    if not source_files:
        print(f"[BatchMigration] No matching files found under {source_root}")
        return report

    print(f"[BatchMigration] Found {len(source_files)} file(s) to migrate.\n")

    for src_path in source_files:
        rel = src_path.relative_to(source_root)
        out_path = output_root / rel
        print(f"  → {rel}")

        try:
            legacy_code = src_path.read_text(encoding="utf-8", errors="replace")

            # Retrieve FAISS context using the legacy code as the semantic query
            faiss_context = "(no FAISS index provided)"
            if faiss_db is not None:
                faiss_context = retrieve_faiss_context(legacy_code[:2000], faiss_db)

            result = run_migration_chain(
                file_path    = src_path,
                legacy_code  = legacy_code,
                llm          = llm,
                faiss_context= faiss_context,
            )
            report.succeeded.append(result)

            if not dry_run:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(result.migrated_code, encoding="utf-8")
                print(f"     Saved → {out_path}")

        except Exception as exc:  # noqa: BLE001
            print(f"     ERROR: {exc}")
            report.failed.append((src_path, exc))

    print(f"\n[BatchMigration] Done.  "
          f"✓ {report.success_count} succeeded  "
          f"✗ {report.failure_count} failed\n")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# 9. DEMO / SMOKE-TEST
# ══════════════════════════════════════════════════════════════════════════════

_DEMO_CPP = """\
#include <iostream>
#include <string>

class ResourceManager {
public:
    ResourceManager(int size) {
        data = new int[size];
        length = size;
    }

    ~ResourceManager() {
        delete[] data;
    }

    void fill(int value) {
        for (int i = 0; i < length; i++) {
            data[i] = value;
        }
    }

    void print() const {
        for (int i = 0; i < length; i++) {
            std::cout << data[i] << " ";
        }
        std::cout << std::endl;
    }

    int getLength() const { return length; }

private:
    int* data;
    int  length;
};

int main() {
    ResourceManager* rm = new ResourceManager(5);
    if (rm == NULL) {
        std::cerr << "Allocation failed" << std::endl;
        return 1;
    }
    rm->fill(42);
    rm->print();
    delete rm;
    return 0;
}
"""

_DEMO_JAVA = """\
package com.example.legacy;

import java.util.ArrayList;
import java.util.List;
import java.util.Collections;

public class OrderService {

    public static class OrderDTO {
        private final String id;
        private final String customerId;
        private final double total;

        public OrderDTO(String id, String customerId, double total) {
            this.id         = id;
            this.customerId = customerId;
            this.total      = total;
        }

        public String getId()         { return id; }
        public String getCustomerId() { return customerId; }
        public double getTotal()      { return total; }

        @Override public String toString() {
            return "OrderDTO{id=" + id + ", customerId=" + customerId + ", total=" + total + "}";
        }
    }

    public List<OrderDTO> getHighValueOrders(List<OrderDTO> orders, double threshold) {
        List<OrderDTO> result = new ArrayList<>();
        for (OrderDTO order : orders) {
            if (order != null && order.getTotal() > threshold) {
                result.add(order);
            }
        }
        return Collections.unmodifiableList(result);
    }

    public String classifyOrder(String tier) {
        String label;
        switch (tier) {
            case "GOLD":     label = "Premium";  break;
            case "SILVER":   label = "Standard"; break;
            case "BRONZE":   label = "Basic";    break;
            default:         label = "Unknown";  break;
        }
        return label;
    }

    public OrderDTO findById(List<OrderDTO> orders, String id) {
        for (OrderDTO o : orders) {
            if (o.getId().equals(id)) return o;
        }
        return null;
    }
}
"""


def run_demo(model_id: str = "bigcode/starcoder2-3b", load_in_4bit: bool = False) -> None:
    """
    Smoke-test both language paths without a real FAISS index.
    Set model_id to 'bigcode/starcoder2-3b' for faster hardware.
    """
    print("=" * 72)
    print("  MIGRATION CHAIN – DEMO MODE")
    print("=" * 72)

    llm = build_starcoder2_llm(model_id=model_id, load_in_4bit=load_in_4bit)

    for filename, source in [("ResourceManager.cpp", _DEMO_CPP),
                              ("OrderService.java",   _DEMO_JAVA)]:
        print(f"\n{'─' * 72}")
        print(f"  Migrating: {filename}")
        print(f"{'─' * 72}")

        result = run_migration_chain(
            file_path   = filename,
            legacy_code = source,
            llm         = llm,
            # No real FAISS index in demo – pass a representative placeholder
            faiss_context = "(demo mode – no FAISS context available)",
        )

        print("── MIGRATED CODE ──────────────────────────────────────────────")
        print(result.migrated_code)
        print("───────────────────────────────────────────────────────────────\n")


# ══════════════════════════════════════════════════════════════════════════════
# 10. CLI ENTRY-POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Legacy-to-Modern Migration Chain (StarCoder2 + LangChain)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          # Demo mode – migrates two built-in snippets
          python migration_chain.py --demo

          # Migrate a single file (needs a running model)
          python migration_chain.py --file ./legacy/Foo.java --output ./modern/Foo.java

          # Batch-migrate a whole directory (with FAISS context)
          python migration_chain.py --repo ./legacy --output-dir ./modern \\
              --faiss ./faiss_index --model bigcode/starcoder2-7b

          # 4-bit quantised run on limited VRAM
          python migration_chain.py --demo --model bigcode/starcoder2-7b --4bit
        """),
    )
    parser.add_argument("--demo",       action="store_true",
                        help="Run the built-in smoke test")
    parser.add_argument("--file",       type=str, default=None,
                        help="Single source file to migrate")
    parser.add_argument("--output",     type=str, default=None,
                        help="Output path for --file mode")
    parser.add_argument("--repo",       type=str, default=None,
                        help="Root directory for batch migration")
    parser.add_argument("--output-dir", type=str, default="./migrated",
                        help="Output directory for batch mode (default: ./migrated)")
    parser.add_argument("--faiss",      type=str, default=None,
                        help="Path to FAISS index directory (optional)")
    parser.add_argument("--model",      type=str, default="bigcode/starcoder2-3b",
                        help="HuggingFace model ID (default: bigcode/starcoder2-3b)")
    parser.add_argument("--4bit",       dest="use_4bit", action="store_true",
                        help="Enable 4-bit quantisation (requires bitsandbytes)")
    args = parser.parse_args()

    # ── Demo ──────────────────────────────────────────────────────────────────
    if args.demo:
        run_demo(model_id=args.model, load_in_4bit=args.use_4bit)

    # ── Single file ───────────────────────────────────────────────────────────
    elif args.file:
        llm = build_starcoder2_llm(model_id=args.model, load_in_4bit=args.use_4bit)
        source = Path(args.file).read_text(encoding="utf-8", errors="replace")

        faiss_db = None
        if args.faiss:
            from langchain_community.vectorstores import FAISS
            from langchain_community.embeddings import HuggingFaceEmbeddings
            emb = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            faiss_db = FAISS.load_local(
                args.faiss, emb, allow_dangerous_deserialization=True
            )

        ctx = retrieve_faiss_context(source[:2000], faiss_db) if faiss_db else "(no FAISS)"
        result = run_migration_chain(args.file, source, llm, ctx)

        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(result.migrated_code, encoding="utf-8")
            print(f"[Done] Written to {args.output}")
        else:
            print(result.migrated_code)

    # ── Batch ─────────────────────────────────────────────────────────────────
    elif args.repo:
        llm = build_starcoder2_llm(model_id=args.model, load_in_4bit=args.use_4bit)

        faiss_db = None
        if args.faiss:
            from langchain_community.vectorstores import FAISS
            from langchain_community.embeddings import HuggingFaceEmbeddings
            emb = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            faiss_db = FAISS.load_local(
                args.faiss, emb, allow_dangerous_deserialization=True
            )

        migrate_directory(args.repo, args.output_dir, llm, faiss_db)

    else:
        parser.print_help()