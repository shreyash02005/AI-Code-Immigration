"""
Code Migration Review Station – FastAPI Backend
================================================
Exposes three endpoints that wire together the full migration pipeline:

  POST /ingest          → background FAISS indexing of a local repo directory
  WS   /ws/migrate      → streams modernised code token-by-token via WebSocket
  POST /verify          → runs the Verification Agent and returns a Trust Score

Dependencies:
    pip install fastapi "uvicorn[standard]" langchain langchain-community \
                langchain-huggingface transformers accelerate torch \
                faiss-cpu sentence-transformers pydantic python-multipart

Run:
    uvicorn migration_api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

# ── stdlib ────────────────────────────────────────────────────────────────────
import asyncio
import enum
import logging
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Optional

# ── FastAPI / Starlette ───────────────────────────────────────────────────────
from fastapi import (
    BackgroundTasks,
    FastAPI,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Pydantic models ───────────────────────────────────────────────────────────
from pydantic import BaseModel, Field, field_validator

# ── LangChain core ────────────────────────────────────────────────────────────
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

# ── LangChain community ───────────────────────────────────────────────────────
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers.language import LanguageParser
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import Language as LCLanguage
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(name)s │ %(message)s")
log = logging.getLogger("migration_api")

# ══════════════════════════════════════════════════════════════════════════════
# 0.  GLOBAL CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

from dotenv import load_dotenv
load_dotenv()

EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
LLM_MODEL_ID      = os.getenv("LLM_MODEL_ID",    "gemini-2.0-flash")
FAISS_INDEX_DIR   = os.getenv("FAISS_INDEX_DIR",  "./faiss_index")
MAX_NEW_TOKENS    = int(os.getenv("MAX_NEW_TOKENS", "2048"))
TEMPERATURE       = float(os.getenv("TEMPERATURE",  "0.1"))
MAX_REPAIR_LOOPS  = 3
COMPILE_TIMEOUT   = 60
RUN_TIMEOUT       = 30
JUNIT_JAR         = os.getenv(
    "JUNIT_JAR",
    "/opt/junit/junit-platform-console-standalone-1.10.2.jar",
)
GTEST_INCLUDE     = os.getenv("GTEST_INCLUDE", "/usr/local/include")
GTEST_LIB         = os.getenv("GTEST_LIB",     "/usr/local/lib")

# ══════════════════════════════════════════════════════════════════════════════
# 1.  APPLICATION STATE  (shared singletons)
# ══════════════════════════════════════════════════════════════════════════════

class AppState:
    """Singleton container for heavy resources loaded once at startup."""
    embeddings:  Optional[GoogleGenerativeAIEmbeddings] = None
    faiss_db:    Optional[FAISS]                  = None
    llm:         Optional[ChatGoogleGenerativeAI] = None
    # Maps job_id → IngestStatus for the /ingest background task
    ingest_jobs: dict[str, "IngestStatus"] = {}

_state = AppState()


# ══════════════════════════════════════════════════════════════════════════════
# 2.  LIFESPAN – load models once on startup
# ══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    log.info("Loading embedding model: %s", EMBEDDING_MODEL)
    _state.embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    # Reload persisted FAISS index if it already exists on disk
    idx_path = Path(FAISS_INDEX_DIR)
    if idx_path.exists():
        log.info("Reloading FAISS index from %s", idx_path)
        _state.faiss_db = FAISS.load_local(
            str(idx_path), _state.embeddings,
            allow_dangerous_deserialization=True,
        )
        if _state.faiss_db:
            log.info("FAISS index ready (%d vectors)", _state.faiss_db.index.ntotal)
        else:
            log.error("FAISS index failed to load correctly.")

    log.info("Loading LLM: %s", LLM_MODEL_ID)
    _state.llm = ChatGoogleGenerativeAI(model=LLM_MODEL_ID, temperature=TEMPERATURE)
    log.info("LLM ready.\n")

    yield  # ← application runs here

    log.info("Shutting down – releasing resources.")
    del _state.llm
    del _state.embeddings


# ══════════════════════════════════════════════════════════════════════════════
# 3.  FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Code Migration Review Station",
    version="1.0.0",
    description=(
        "LangChain-powered REST + WebSocket API that ingests legacy Java/C++ "
        "codebases, streams modernised output token-by-token, and verifies "
        "correctness with an agentic test-and-repair loop."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  PYDANTIC SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class IngestRequest(BaseModel):
    directory: str = Field(
        ...,
        description="Absolute or relative path to the repository root to index.",
        examples=["/home/user/legacy_repo"],
    )

    @field_validator("directory")
    @classmethod
    def directory_must_exist(cls, v: str) -> str:
        if not Path(v).exists():
            raise ValueError(f"Directory does not exist: {v!r}")
        return v


class IngestStatus(BaseModel):
    job_id:      str
    status:      str                        # "queued" | "running" | "done" | "error"
    directory:   str
    files_found: int   = 0
    chunks:      int   = 0
    vectors:     int   = 0
    error:       Optional[str] = None
    elapsed_sec: float = 0.0


class MigrateRequest(BaseModel):
    """Sent over the WebSocket as JSON after the connection is established."""
    file_path:    str  = Field(..., description="Path used for language routing.")
    legacy_code:  str  = Field(..., description="Raw source code to migrate.")
    faiss_top_k:  int  = Field(4, ge=1, le=20, description="Context chunks to retrieve.")


class VerifyRequest(BaseModel):
    file_path:     str = Field(..., description="Used for language detection (.java / .cpp).")
    legacy_code:   str = Field(..., description="Original source code.")
    modern_code:   str = Field(..., description="Modernised source code to verify.")
    max_repairs:   int = Field(MAX_REPAIR_LOOPS, ge=0, le=5)


class VerifyResponse(BaseModel):
    trust_score:       bool              # True = all tests passed
    legacy_baseline:   bool              # True = legacy code itself compiled & passed
    repair_attempts:   int               # how many LLM repair rounds were needed
    final_code:        str               # last code version (passing or last-tried)
    stderr_log:        str               # concatenated stderr from all attempts
    stdout_log:        str               # concatenated stdout (test runner output)
    elapsed_sec:       float


# ══════════════════════════════════════════════════════════════════════════════
# 5.  LANGUAGE HELPERS  (shared by /migrate and /verify)
# ══════════════════════════════════════════════════════════════════════════════

class Language(enum.Enum):
    JAVA = "java"
    CPP  = "cpp"

_EXT_MAP: dict[str, Language] = {
    ".java": Language.JAVA,
    ".cpp":  Language.CPP,
    ".cc":   Language.CPP,
    ".cxx":  Language.CPP,
}
_LC_LANG_MAP: dict[Language, LCLanguage] = {
    Language.JAVA: LCLanguage.JAVA,
    Language.CPP:  LCLanguage.CPP,
}

def detect_language(file_path: str | Path) -> Language:
    ext = Path(file_path).suffix.lower()
    if ext not in _EXT_MAP:
        raise ValueError(f"Unsupported extension '{ext}'. Supported: {list(_EXT_MAP)}")
    return _EXT_MAP[ext]

def extract_class_name(code: str, language: Language) -> str:
    if language is Language.JAVA:
        m = re.search(r"public\s+(?:class|interface|enum|record)\s+(\w+)", code)
    else:
        m = re.search(r"class\s+(\w+)", code)
    return m.group(1) if m else "Subject"

_FENCE_RE = re.compile(r"```[\w]*\n?|~~~[\w]*\n?", re.MULTILINE)
_PROSE_RE = re.compile(
    r"^(Here is|Here'?s|Below is|Sure[,!]?|Certainly[,!]?).*?\n",
    re.IGNORECASE | re.MULTILINE,
)

def clean_output(raw: str) -> str:
    text = _FENCE_RE.sub("", raw)
    text = _PROSE_RE.sub("", text, count=1)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# 6.  RULESETS  (injected into migration & repair prompts)
# ══════════════════════════════════════════════════════════════════════════════

CPP_RULES: list[str] = [
    "RAII-01: Replace raw new/delete with std::make_unique<T>() or std::make_shared<T>().",
    "RAII-02: Apply Rule of Zero – remove destructors that only free smart-pointer members.",
    "NULL-01: Replace NULL/0 pointer sentinels with nullptr.",
    "CONT-01: Replace C-arrays with std::array<T,N> (fixed) or std::vector<T> (dynamic).",
    "LOOP-01: Replace index-based full-range loops with range-based for (const auto& e : c).",
    "MISC-01: Replace typedef with using. Mark overrides with override keyword.",
]

JAVA_RULES: list[str] = [
    "RECORD-01: Convert pure-DTO classes (only final fields + canonical ctor) to Java records.",
    "STREAM-01: Replace imperative loops that build/filter/transform collections with Stream API.",
    "STREAM-02: Use Collectors.toUnmodifiableList() instead of Collections.unmodifiableList().",
    "SWITCH-01: Replace value-producing switch-statements with switch-expressions (arrow syntax).",
    "SWITCH-02: Ensure switch-expressions are exhaustive; list every enum case explicitly.",
    "OPT-01: Replace null-returning methods with Optional<T>. Wrap with Optional.ofNullable().",
    "OPT-02: Replace null-check call sites with optional.map()/orElse()/ifPresent() chains.",
]

def format_ruleset(language: Language) -> str:
    rules = CPP_RULES if language is Language.CPP else JAVA_RULES
    return "\n".join(f"  {i+1}. {r}" for i, r in enumerate(rules))


# ══════════════════════════════════════════════════════════════════════════════
# 7.  PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

_MIGRATION_PROMPT = PromptTemplate(
    input_variables=["legacy_code", "faiss_context", "ruleset"],
    template="""\
You are an expert code migration engine. Modernise the legacy source code below.

════════════════════════════════════════════════════════════
ABSOLUTE CONSTRAINTS
════════════════════════════════════════════════════════════
CONSTRAINT-1 ▸ PRESERVE SIGNATURES – Do NOT change any public method names,
  parameter types, return types, class names, or package/namespace declarations.
CONSTRAINT-2 ▸ RAW CODE OUTPUT ONLY – Output ONLY raw source code.
  No markdown fences, no language tags, no explanatory prose.
  The first character of your response must be the first character of the file.
CONSTRAINT-3 ▸ COMPLETENESS – Emit the full migrated file; never truncate.

════════════════════════════════════════════════════════════
RETRIEVED CONTEXT (similar modernised patterns)
════════════════════════════════════════════════════════════
{faiss_context}

════════════════════════════════════════════════════════════
MODERNISATION RULESET
════════════════════════════════════════════════════════════
{ruleset}

════════════════════════════════════════════════════════════
LEGACY SOURCE CODE
════════════════════════════════════════════════════════════
{legacy_code}

MODERNISED CODE (raw output only):
""",
)

_REPAIR_PROMPT = PromptTemplate(
    input_variables=["language", "modernised_code", "error_log", "attempt"],
    template="""\
You are an expert {language} engineer. Fix the modernised code so its tests pass.

CONSTRAINT-1 ▸ REFACTOR FOR LOGIC PARITY – Match the original behaviour exactly.
CONSTRAINT-2 ▸ PRESERVE PUBLIC SIGNATURES – Keep all public API unchanged.
CONSTRAINT-3 ▸ RAW CODE OUTPUT ONLY – No markdown, no prose.
CONSTRAINT-4 ▸ COMPLETENESS – Emit the full file; never truncate.

ATTEMPT: {attempt}/{max_repairs}

FAILING MODERNISED CODE:
{modernised_code}

COMPILER / TEST-RUNNER ERRORS:
{error_log}

FIXED CODE (raw, no markdown):
""",
)

_JAVA_TEST_PROMPT = PromptTemplate(
    input_variables=["legacy_code", "class_name"],
    template="""\
Generate a JUnit 5 test class named {class_name}Test for the Java class below.
Output ONLY raw Java. No markdown. Import org.junit.jupiter.api.*.
Cover: normal cases, edge cases, null inputs, empty collections.
First character must be 'import' or 'package'.

LEGACY CLASS:
{legacy_code}

JUNIT 5 TEST CLASS:
""",
)

_CPP_TEST_PROMPT = PromptTemplate(
    input_variables=["legacy_code", "class_name"],
    template="""\
Generate a GoogleTest file for the C++ code below.
Output ONLY raw C++. No markdown. #include "{class_name}.h".
Include TEST() / TEST_F() cases and a main() calling RUN_ALL_TESTS().
First character must be '#'.

LEGACY CODE:
{legacy_code}

GOOGLETEST FILE:
""",
)


# ══════════════════════════════════════════════════════════════════════════════
# 8.  ENDPOINT 1 – POST /ingest  (background FAISS indexing)
# ══════════════════════════════════════════════════════════════════════════════

def _ingest_task(job_id: str, directory: str) -> None:
    """
    Background task: walk directory, chunk Java/C++ files, embed, save FAISS.
    Mutates _state.ingest_jobs[job_id] in place with live progress.
    """
    job  = _state.ingest_jobs[job_id]
    job.status = "running"
    t0   = time.perf_counter()
    root = Path(directory).resolve()

    try:
        # ── Load source files ─────────────────────────────────────────────────
        all_docs = []
        for suffix, lc_lang in [(".java", LCLanguage.JAVA), (".cpp", LCLanguage.CPP)]:
            loader = GenericLoader.from_filesystem(
                str(root),
                glob=f"**/*{suffix}",
                suffixes=[suffix],
                parser=LanguageParser(language=lc_lang, parser_threshold=0),
            )
            docs = loader.load()
            log.info("[Ingest %s] %s: %d doc(s)", job_id, suffix, len(docs))
            all_docs.extend(docs)

        job.files_found = len(all_docs)

        if not all_docs:
            job.status = "done"
            job.elapsed_sec = time.perf_counter() - t0
            return

        # ── Chunk ─────────────────────────────────────────────────────────────
        chunks = []
        for lc_lang, tag in [(LCLanguage.JAVA, "java"), (LCLanguage.CPP, "cpp")]:
            group = [
                d for d in all_docs
                if d.metadata.get("language", "").lower() == tag
            ]
            if not group:
                continue
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=lc_lang, chunk_size=1000, chunk_overlap=150
            )
            chunks.extend(splitter.split_documents(group))

        job.chunks = len(chunks)
        log.info("[Ingest %s] %d chunk(s) produced", job_id, len(chunks))

        # ── Embed & build FAISS ───────────────────────────────────────────────
        db = FAISS.from_documents(chunks, _state.embeddings)
        Path(FAISS_INDEX_DIR).mkdir(parents=True, exist_ok=True)
        db.save_local(FAISS_INDEX_DIR)
        _state.faiss_db = db          # hot-swap the live index

        job.vectors     = db.index.ntotal
        job.status      = "done"
        job.elapsed_sec = time.perf_counter() - t0
        log.info("[Ingest %s] Done – %d vectors saved.", job_id, db.index.ntotal)

    except Exception as exc:
        log.exception("[Ingest %s] Failed: %s", job_id, exc)
        job.status      = "error"
        job.error       = str(exc)
        job.elapsed_sec = time.perf_counter() - t0


@app.post(
    "/ingest",
    response_model=IngestStatus,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger background FAISS indexing of a local directory",
    tags=["Ingestion"],
)
async def ingest(body: IngestRequest, background_tasks: BackgroundTasks) -> IngestStatus:
    """
    Accepts a `directory` path and enqueues a background LangChain indexing
    task. Returns immediately with a `job_id` that can be polled via
    `GET /ingest/{job_id}`.
    """
    if _state.embeddings is None:
        raise HTTPException(503, "Embedding model not ready yet.")

    job_id = str(uuid.uuid4())
    job    = IngestStatus(job_id=job_id, status="queued", directory=body.directory)
    _state.ingest_jobs[job_id] = job

    background_tasks.add_task(_ingest_task, job_id, body.directory)
    log.info("Ingest job %s queued for %s", job_id, body.directory)
    return job


@app.get(
    "/ingest/{job_id}",
    response_model=IngestStatus,
    summary="Poll the status of a background ingestion job",
    tags=["Ingestion"],
)
async def ingest_status(job_id: str) -> IngestStatus:
    job = _state.ingest_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id!r} not found.")
    return job


# ══════════════════════════════════════════════════════════════════════════════
# 9.  ENDPOINT 2 – WS /ws/migrate  (token-by-token streaming)
# ══════════════════════════════════════════════════════════════════════════════

def _retrieve_faiss_context(query: str, top_k: int) -> str:
    """Return top-k FAISS results joined as a single context string."""
    if _state.faiss_db is None:
        return "(FAISS index not yet built – run POST /ingest first)"
    
    try:
        docs = _state.faiss_db.similarity_search(query, k=top_k)
    except Exception as e:
        log.error(f"FAISS search failed: {e}")
        return f"(FAISS search error: {e})"
    if not docs:
        return "(no relevant context retrieved)"
    sep = "\n\n─── retrieved snippet ───\n\n"
    return sep.join(d.page_content for d in docs)


async def _stream_generation(
    prompt_text: str,
    websocket: WebSocket,
) -> str:
    """
    Stream tokens from Gemini directly to the WebSocket.
    """
    if _state.llm is None:
        log.error("LLM not initialized for streaming")
        await websocket.send_json({"type": "error", "data": "LLM not ready."})
        return ""

    full_text = ""
    async for chunk in _state.llm.astream(prompt_text):
        token = chunk.content
        full_text += str(token)
        await websocket.send_json({"type": "token", "data": token})

    return clean_output(full_text)


@app.websocket("/ws/migrate")
async def ws_migrate(websocket: WebSocket) -> None:
    """
    WebSocket endpoint: streams modernised code token-by-token.

    Protocol (client → server):
        Send a JSON object matching MigrateRequest immediately after connecting.

    Protocol (server → client):
        { "type": "token",    "data": "<token_text>" }   ← repeated per token
        { "type": "done",     "data": "<full_clean_code>","meta": {...} }
        { "type": "error",    "data": "<error_message>" }
    """
    await websocket.accept()
    log.info("WS /ws/migrate – client connected")

    try:
        # ── 1. Receive migration request ──────────────────────────────────────
        raw = await asyncio.wait_for(websocket.receive_json(), timeout=30)
        req  = MigrateRequest(**raw)
        lang = detect_language(req.file_path)

        await websocket.send_json({
            "type": "status",
            "data": f"Detected language: {lang.name}. Retrieving context …",
        })

        # ── 2. Retrieve FAISS context ─────────────────────────────────────────
        faiss_context = await asyncio.get_event_loop().run_in_executor(
            None,
            _retrieve_faiss_context,
            req.legacy_code[:2000],
            req.faiss_top_k,
        )

        await websocket.send_json({
            "type": "status",
            "data": f"Context retrieved ({len(faiss_context)} chars). Generating …",
        })

        # ── 3. Build prompt ───────────────────────────────────────────────────
        ruleset      = format_ruleset(lang)
        prompt_text  = _MIGRATION_PROMPT.format(
            legacy_code   = req.legacy_code,
            faiss_context = faiss_context,
            ruleset       = ruleset,
        )

        # ── 4. Stream generation ──────────────────────────────────────────────
        if _state.llm is None:
            await websocket.send_json({"type": "error", "data": "LLM not ready."})
            return

        final_code = await _stream_generation(prompt_text, websocket)

        # ── 5. Send completion signal ─────────────────────────────────────────
        await websocket.send_json({
            "type": "done",
            "data": final_code,
            "meta": {
                "language":   lang.name,
                "file_path":  req.file_path,
                "char_count": len(final_code),
            },
        })
        log.info("WS /ws/migrate – generation complete (%d chars)", len(final_code))

    except WebSocketDisconnect:
        log.info("WS /ws/migrate – client disconnected")

    except asyncio.TimeoutError:
        await websocket.send_json({
            "type": "error",
            "data": "Timed out waiting for migration request from client.",
        })

    except Exception as exc:
        log.exception("WS /ws/migrate – unhandled error: %s", exc)
        try:
            await websocket.send_json({"type": "error", "data": str(exc)})
        except Exception:
            pass

    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════════════════
# 10.  ENDPOINT 3 – POST /verify  (Verification Agent + Trust Score)
# ══════════════════════════════════════════════════════════════════════════════

# ── 10a. Compilation sandbox helpers ─────────────────────────────────────────

@dataclass
class _CompileResult:
    success:    bool
    stdout:     str
    stderr:     str
    returncode: int


def _run_subprocess(cmd: list[str], cwd: str, timeout: int) -> _CompileResult:
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd
        )
        return _CompileResult(p.returncode == 0, p.stdout, p.stderr, p.returncode)
    except subprocess.TimeoutExpired:
        return _CompileResult(False, "", f"Timed out after {timeout}s", -1)
    except Exception as exc:
        return _CompileResult(False, "", str(exc), -1)


def _compile_run_java(
    sandbox: Path, subject_code: str, test_code: str, class_name: str
) -> _CompileResult:
    (sandbox / f"{class_name}.java").write_text(subject_code, encoding="utf-8")
    (sandbox / f"{class_name}Test.java").write_text(test_code, encoding="utf-8")

    cwd = str(sandbox)
    cp  = f".{os.pathsep}{JUNIT_JAR}"

    # Compile
    compile_r = _run_subprocess(
        ["javac", "-cp", cp, f"{class_name}.java", f"{class_name}Test.java"],
        cwd, COMPILE_TIMEOUT,
    )
    if not compile_r.success:
        return compile_r

    # Run
    return _run_subprocess(
        ["java", "-jar", JUNIT_JAR, "--classpath", ".",
         "--select-class", f"{class_name}Test", "--fail-if-no-tests"],
        cwd, RUN_TIMEOUT,
    )


def _extract_cpp_header(cpp_code: str) -> str:
    lines = [
        ln for ln in cpp_code.splitlines()
        if ln.strip().startswith(
            ("#include", "class ", "struct ", "namespace ", "using ", "typedef ")
        )
    ]
    return "#pragma once\n" + "\n".join(lines)


def _compile_run_cpp(
    sandbox: Path, subject_code: str, test_code: str, class_name: str
) -> _CompileResult:
    (sandbox / f"{class_name}.h").write_text(
        _extract_cpp_header(subject_code), encoding="utf-8"
    )
    (sandbox / f"{class_name}.cpp").write_text(subject_code, encoding="utf-8")
    (sandbox / f"{class_name}_test.cpp").write_text(test_code, encoding="utf-8")

    binary = sandbox / "runner"
    compile_r = _run_subprocess(
        [
            "g++", "-std=c++17",
            "-I", GTEST_INCLUDE, "-I", str(sandbox),
            f"{class_name}.cpp", f"{class_name}_test.cpp",
            "-L", GTEST_LIB, "-lgtest", "-lgtest_main", "-lpthread",
            "-o", str(binary),
        ],
        str(sandbox), COMPILE_TIMEOUT,
    )
    if not compile_r.success:
        return compile_r
    return _run_subprocess([str(binary)], str(sandbox), RUN_TIMEOUT)


def _sandbox_run(
    subject_code: str, test_code: str, language: Language
) -> _CompileResult:
    class_name = extract_class_name(subject_code, language)
    with tempfile.TemporaryDirectory(prefix="verify_") as tmp:
        sandbox = Path(tmp)
        if language is Language.JAVA:
            return _compile_run_java(sandbox, subject_code, test_code, class_name)
        return _compile_run_cpp(sandbox, subject_code, test_code, class_name)


# ── 10b. Test generation (non-streaming, synchronous) ────────────────────────

def _llm_invoke_sync(prompt_text: str) -> str:
    """Blocking single-shot generation (used for test generation and repair)."""
    if _state.llm is None:
        raise RuntimeError("LLM not ready.")
    result = _state.llm.invoke(prompt_text)
    return clean_output(str(result.content))


def _generate_test(legacy_code: str, language: Language) -> str:
    class_name = extract_class_name(legacy_code, language)
    prompt_tmpl = _JAVA_TEST_PROMPT if language is Language.JAVA else _CPP_TEST_PROMPT
    prompt_text  = prompt_tmpl.format(
        legacy_code=legacy_code, class_name=class_name
    )
    return _llm_invoke_sync(prompt_text)


# ── 10c. Repair loop ──────────────────────────────────────────────────────────

def _repair_loop(
    modern_code: str,
    test_code:   str,
    language:    Language,
    fail_result: _CompileResult,
    max_repairs: int,
) -> tuple[str, list[_CompileResult], int]:
    """
    Returns (final_code, all_results, repair_count).
    """
    current_code   = modern_code
    current_result = fail_result
    all_results    = [fail_result]

    for attempt in range(1, max_repairs + 1):
        error_log = (
            f"=== STDERR ===\n{current_result.stderr.strip()}\n\n"
            f"=== STDOUT ===\n{current_result.stdout.strip()}\n\n"
            f"=== EXIT CODE: {current_result.returncode} ==="
        )

        # Ensure we are using the name from the Enum instance correctly
        lang_name = str(language.name).lower().capitalize()
        prompt_text = _REPAIR_PROMPT.format(
            language       = lang_name,
            modernised_code= current_code,
            error_log      = error_log,
            attempt        = str(attempt),
            max_repairs    = str(max_repairs),
        )
        repaired = _llm_invoke_sync(prompt_text)
        result   = _sandbox_run(repaired, test_code, language)
        all_results.append(result)
        current_code   = repaired
        current_result = result

        log.info(
            "[Verify] repair %d/%d → %s (exit %d)",
            attempt, max_repairs,
            "PASS" if result.success else "FAIL",
            result.returncode,
        )
        if result.success:
            return current_code, all_results, attempt

    return current_code, all_results, max_repairs


# ── 10d. /verify endpoint ─────────────────────────────────────────────────────

@app.post(
    "/verify",
    response_model=VerifyResponse,
    summary="Run Verification Agent and return Trust Score",
    tags=["Verification"],
)
async def verify(body: VerifyRequest) -> VerifyResponse:
    """
    1. Detects language from `file_path` extension.
    2. Generates a unit-test suite for `legacy_code` (JUnit 5 or GoogleTest).
    3. Runs tests against `legacy_code` (baseline).
    4. Runs tests against `modern_code`.
    5. If modern code fails, triggers agentic repair loop (≤ `max_repairs`).
    6. Returns a `trust_score` (True = all tests passed) plus full logs.
    """
    if _state.llm is None:
        raise HTTPException(503, "LLM not ready yet.")

    try:
        lang = detect_language(body.file_path)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    t0 = time.perf_counter()
    loop = asyncio.get_event_loop()

    # ── Run in a thread pool so we don't block the event loop ────────────────
    def _run_full_verify() -> dict:
        # 1. Generate tests
        log.info("[Verify] Generating %s tests …", lang.name)
        test_code = _generate_test(body.legacy_code, lang)

        # 2. Legacy baseline
        log.info("[Verify] Running legacy baseline …")
        legacy_r = _sandbox_run(body.legacy_code, test_code, lang)
        log.info("[Verify] Legacy baseline: %s", "PASS" if legacy_r.success else "FAIL")

        # 3. Modern code – first attempt
        log.info("[Verify] Running modern code …")
        modern_r = _sandbox_run(body.modern_code, test_code, lang)
        log.info("[Verify] Modern code: %s", "PASS" if modern_r.success else "FAIL")

        all_modern_results = [modern_r]
        repair_count       = 0
        final_code         = body.modern_code

        # 4. Repair loop (if needed)
        if not modern_r.success and body.max_repairs > 0:
            log.info("[Verify] Launching repair loop (max=%d) …", body.max_repairs)
            final_code, all_modern_results, repair_count = _repair_loop(
                body.modern_code, test_code, lang, modern_r, body.max_repairs
            )

        # 5. Aggregate logs
        stderr_parts = []
        stdout_parts = []
        for i, r in enumerate(all_modern_results):
            label = f"attempt_{i}"
            if r.stderr.strip():
                stderr_parts.append(f"=== {label} STDERR ===\n{r.stderr.strip()}")
            if r.stdout.strip():
                stdout_parts.append(f"=== {label} STDOUT ===\n{r.stdout.strip()}")

        return {
            "trust_score":     all_modern_results[-1].success,
            "legacy_baseline": legacy_r.success,
            "repair_attempts": repair_count,
            "final_code":      final_code,
            "stderr_log":      "\n\n".join(stderr_parts) or "(empty)",
            "stdout_log":      "\n\n".join(stdout_parts) or "(empty)",
            "elapsed_sec":     time.perf_counter() - t0,
        }

    result_dict = await loop.run_in_executor(None, _run_full_verify)
    return VerifyResponse(**result_dict)


# ══════════════════════════════════════════════════════════════════════════════
# 11.  HEALTH & METADATA ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health", tags=["Meta"])
async def health() -> dict:
    """Returns service readiness information."""
    return {
        "status": "ok",
        "llm_loaded":        _state.llm     is not None,
        "embeddings_loaded": _state.embeddings    is not None,
        "faiss_ready":       _state.faiss_db      is not None,
        "faiss_vectors":     (_state.faiss_db.index.ntotal if _state.faiss_db and hasattr(_state.faiss_db, 'index') else 0),
        "active_ingest_jobs": len(_state.ingest_jobs),
    }


@app.get("/", include_in_schema=False)
async def root() -> JSONResponse:
    return JSONResponse({
        "service": "Code Migration Review Station",
        "docs":    "/docs",
        "health":  "/health",
    })