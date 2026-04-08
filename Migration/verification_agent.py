"""
Verification Agent – Legacy-to-Modern Code Migration Engine
============================================================
Generates language-appropriate unit tests, compiles and runs them against
both legacy and modernised code, and drives an agentic repair loop that
feeds compiler/runtime errors back to the LLM until all tests pass or the
retry budget is exhausted.

Pipeline:
  Legacy Code
      │
      ▼
  TestGeneratorAgent     ← LLM generates JUnit 5 / GoogleTest suite
      │
      ▼
  CompilationSandbox     ← subprocess: compile + run legacy  (baseline)
      │
      ▼
  CompilationSandbox     ← subprocess: compile + run modern  (verification)
      │ (on failure)
      ▼
  RepairAgent (≤3 retries)
      ├─ Passes: modernised code + stderr + "Refactor for Logic Parity" prompt
      ├─ Receives: patched code from LLM
      └─ Re-runs CompilationSandbox → repeat until pass or budget exhausted
      │
      ▼
  VerificationReport     ← full audit trail returned to caller

Dependencies:
    pip install langchain langchain-community langchain-huggingface \
                transformers accelerate torch
    # Runtime compilers (must be on PATH):
    #   Java:  javac, java  (JDK ≥ 17),  junit-platform-console-standalone JAR
    #   C++:   g++ (≥ C++17), GoogleTest installed (or fetched via CMake)
"""

from __future__ import annotations

import enum
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ── LangChain ────────────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

# ══════════════════════════════════════════════════════════════════════════════
# 0.  CONSTANTS & CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

MAX_REPAIR_ATTEMPTS = 3          # agentic loop retry budget
COMPILE_TIMEOUT_SEC = 60         # seconds before a compile step is killed
RUN_TIMEOUT_SEC     = 30         # seconds before a test run is killed

# Path to the JUnit 5 standalone console launcher JAR.
# Download from: https://repo1.maven.org/maven2/org/junit/platform/
#   junit-platform-console-standalone/<version>/
# Set via env var JUNIT_JAR or override the constant below.
JUNIT_JAR = os.environ.get(
    "JUNIT_JAR",
    "/opt/junit/junit-platform-console-standalone-1.10.2.jar",
)

# GoogleTest include / lib paths (used only for C++).
# Override via env vars or set here.
GTEST_INCLUDE = os.environ.get("GTEST_INCLUDE", "/usr/local/include")
GTEST_LIB     = os.environ.get("GTEST_LIB",     "/usr/local/lib")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  LANGUAGE DETECTION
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


def detect_language(file_path: str | Path) -> Language:
    ext = Path(file_path).suffix.lower()
    if ext not in _EXT_MAP:
        raise ValueError(f"Unsupported extension '{ext}'. Supported: {list(_EXT_MAP)}")
    return _EXT_MAP[ext]


# ══════════════════════════════════════════════════════════════════════════════
# 2.  DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CompilationResult:
    """Outcome of one compile + run cycle."""
    phase:        str            # "legacy_baseline" | "modern_attempt_N"
    success:      bool
    stdout:       str
    stderr:       str
    returncode:   int
    elapsed_sec:  float
    sandbox_dir:  str            # temp directory used (for debugging)


@dataclass
class RepairAttempt:
    attempt_number: int
    error_log:      str          # stderr that triggered the repair
    repaired_code:  str          # code produced by the LLM
    result:         Optional[CompilationResult] = None


@dataclass
class VerificationReport:
    """Full audit trail returned to the caller."""
    file_path:          Path
    language:           Language
    legacy_code:        str
    modernised_code:    str       # original (pre-repair) modernised code
    generated_test:     str       # the test suite produced by the LLM
    legacy_baseline:    CompilationResult
    modern_attempts:    list[CompilationResult]
    repair_attempts:    list[RepairAttempt]
    final_code:         str       # last code that passed, or last attempted
    final_success:      bool
    total_elapsed_sec:  float

    # ── convenience helpers ───────────────────────────────────────────────────
    def summary(self) -> str:
        status = "✓ PASSED" if self.final_success else "✗ FAILED"
        return (
            f"{status} | {self.language.name} | {self.file_path.name} | "
            f"{len(self.repair_attempts)} repair(s) | "
            f"{self.total_elapsed_sec:.1f}s total"
        )


# ══════════════════════════════════════════════════════════════════════════════
# 3.  TEST-GENERATION PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

_JAVA_TEST_PROMPT = PromptTemplate(
    input_variables=["legacy_code", "class_name"],
    template="""\
You are an expert Java test engineer. Generate a comprehensive dependency-free unit-test \
class for the legacy Java class provided below.

STRICT OUTPUT RULES:
  • Output ONLY raw Java source code. No markdown fences, no explanation.
  • The test class MUST be named {class_name}Test.
  • Use standard Java 'assert' statements and include a 'public static void main(String[] args)' method to run the tests.
  • Cover: normal cases, edge cases, null inputs, empty collections.
  • Do NOT import or reference any class that is not in the standard library.
  • The first character of your response must be 'class' or 'import' or 'package'.

LEGACY CLASS TO TEST:
{legacy_code}

JAVA TEST CLASS (raw Java, no markdown):
""",
)

_CPP_TEST_PROMPT = PromptTemplate(
    input_variables=["legacy_code", "class_name"],
    template="""\
You are an expert C++ test engineer. Generate a comprehensive dependency-free unit-test \
file for the legacy C++ code provided below.

STRICT OUTPUT RULES:
  • Output ONLY raw C++ source code. No markdown fences, no explanation.
  • #include "{class_name}.h" (assume the header exists alongside this file).
  • Use standard <cassert> macro assert(). Include an int main() that runs the assertions.
  • Cover: normal cases, edge cases, null/nullptr inputs, boundary values.
  • The first character of your response must be '#'.

LEGACY CODE TO TEST:
{legacy_code}

C++ TEST FILE (raw C++, no markdown):
""",
)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  REPAIR PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

_REPAIR_PROMPT = PromptTemplate(
    input_variables=["language", "modernised_code", "error_log", "attempt"],
    template="""\
You are an expert {language} engineer performing code repair.

A modernised {language} file failed its unit tests. Your task is to fix it.

════════════════════════════════════════════════════════════════
ABSOLUTE CONSTRAINTS
════════════════════════════════════════════════════════════════
CONSTRAINT-1 ▸ REFACTOR FOR LOGIC PARITY
  The modernised code must produce EXACTLY the same observable behaviour as the
  original legacy code for all inputs. Fix any logic regressions introduced
  during modernisation.

CONSTRAINT-2 ▸ PRESERVE PUBLIC SIGNATURES
  Do NOT alter any public method name, parameter types, parameter order,
  return type, class name, or package/namespace declaration. Only fix
  implementation bodies and private internals.

CONSTRAINT-3 ▸ RAW CODE OUTPUT ONLY
  Output ONLY raw source code. No markdown fences (``` or ~~~), no language
  tags, no explanatory text before or after the code.
  The very first character must be the first character of the source file.

CONSTRAINT-4 ▸ COMPLETENESS
  Output the FULL file. Never truncate or use '// ... rest unchanged'.

════════════════════════════════════════════════════════════════
REPAIR ATTEMPT: {attempt} / {max_attempts}
════════════════════════════════════════════════════════════════

MODERNISED CODE THAT FAILED:
{modernised_code}

COMPILER / TEST-RUNNER ERROR LOG:
{error_log}

FIXED CODE (raw {language}, no markdown):
""",
)

_MAX_ATTEMPTS_PLACEHOLDER = str(MAX_REPAIR_ATTEMPTS)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  OUTPUT CLEANER  (belt-and-suspenders markdown stripper)
# ══════════════════════════════════════════════════════════════════════════════

_FENCE_RE  = re.compile(r"```[\w]*\n?|~~~[\w]*\n?", re.MULTILINE)
_PROSE_RE  = re.compile(
    r"^(Here is|Here'?s|Below is|Sure[,!]?|Certainly[,!]?|Of course[,!]?).*?\n",
    re.IGNORECASE | re.MULTILINE,
)


def clean_llm_output(raw: str) -> str:
    text = _FENCE_RE.sub("", raw)
    text = _PROSE_RE.sub("", text, count=1)
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# 6.  GOOGLE GEMINI SETUP
# ══════════════════════════════════════════════════════════════════════════════

def build_llm(model_id: str = "gemini-2.5-flash", **kwargs) -> ChatGoogleGenerativeAI:
    """Load Gemini API."""
    print(f"[LLM] Loading '{model_id}' …")
    return ChatGoogleGenerativeAI(model=model_id, temperature=0.1)


def build_chain(llm: ChatGoogleGenerativeAI, prompt: PromptTemplate):
    """Assemble a simple LCEL chain: prompt → LLM → parse → clean."""
    return (
        RunnablePassthrough()
        | prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(clean_llm_output)
    )


# ══════════════════════════════════════════════════════════════════════════════
# 7.  TEST GENERATION  (requirement §1)
# ══════════════════════════════════════════════════════════════════════════════

def extract_class_name(code: str, language: Language) -> str:
    """Best-effort extraction of the primary public class / file name."""
    if language is Language.JAVA:
        m = re.search(r"public\s+(?:class|interface|enum|record)\s+(\w+)", code)
        return m.group(1) if m else "Subject"
    else:  # CPP
        # Use the first class name, or fall back to "Subject"
        m = re.search(r"class\s+(\w+)", code)
        return m.group(1) if m else "Subject"


def generate_test(
    legacy_code: str,
    language: Language,
    llm: ChatGoogleGenerativeAI,
) -> str:
    """
    Use the LLM to produce a complete test suite for *legacy_code*.

    Returns raw source code (JUnit 5 for Java, GoogleTest for C++).
    """
    class_name = extract_class_name(legacy_code, language)
    prompt = _JAVA_TEST_PROMPT if language is Language.JAVA else _CPP_TEST_PROMPT
    chain  = build_chain(llm, prompt)

    print(f"[TestGenerator] Generating {language.name} test for '{class_name}' …")
    test_code = chain.invoke({"legacy_code": legacy_code, "class_name": class_name})
    print(f"[TestGenerator] ✓ {len(test_code)} chars generated.\n")
    return test_code


# ══════════════════════════════════════════════════════════════════════════════
# 8.  COMPILATION SANDBOX  (requirement §2)
#     All file I/O and subprocess calls are isolated inside a temp directory.
# ══════════════════════════════════════════════════════════════════════════════

# ── 8a. Java sandbox ──────────────────────────────────────────────────────────

def _write_java_sandbox(
    sandbox: Path,
    subject_code: str,
    test_code: str,
    class_name: str,
) -> None:
    """Write subject + test sources into *sandbox*."""
    (sandbox / f"{class_name}.java").write_text(subject_code, encoding="utf-8")
    (sandbox / f"{class_name}Test.java").write_text(test_code, encoding="utf-8")


def _run_java(
    sandbox: Path,
    class_name: str,
    phase: str,
) -> CompilationResult:
    """
    1. javac  – compile both source files.
    2. java   – run the test class directly.
    """
    t0 = time.perf_counter()

    # ── Compile ───────────────────────────────────────────────────────────────
    compile_cmd = [
        "javac",
        f"{class_name}.java",
        f"{class_name}Test.java",
    ]
    compile_proc = subprocess.run(
        compile_cmd,
        capture_output=True, text=True,
        timeout=COMPILE_TIMEOUT_SEC,
        cwd=str(sandbox),
    )
    if compile_proc.returncode != 0:
        return CompilationResult(
            phase=phase, success=False,
            stdout=compile_proc.stdout, stderr=compile_proc.stderr,
            returncode=compile_proc.returncode,
            elapsed_sec=time.perf_counter() - t0,
            sandbox_dir=str(sandbox),
        )

    # ── Run tests ─────────────────────────────────────────────────────────────
    run_cmd = [
        "java", "-ea", f"{class_name}Test"
    ]
    run_proc = subprocess.run(
        run_cmd,
        capture_output=True, text=True,
        timeout=RUN_TIMEOUT_SEC,
        cwd=str(sandbox),
    )
    elapsed = time.perf_counter() - t0
    return CompilationResult(
        phase=phase,
        success=(run_proc.returncode == 0),
        stdout=run_proc.stdout,
        stderr=run_proc.stderr,
        returncode=run_proc.returncode,
        elapsed_sec=elapsed,
        sandbox_dir=str(sandbox),
    )


# ── 8b. C++ sandbox ───────────────────────────────────────────────────────────

def _write_cpp_sandbox(
    sandbox: Path,
    subject_code: str,
    test_code: str,
    class_name: str,
) -> None:
    """Write subject (.cpp + minimal .h) and test source into *sandbox*."""
    # Write the header (just declares the class so the test can include it)
    header_path = sandbox / f"{class_name}.h"
    header_path.write_text(
        f"// Auto-generated header for sandbox compilation\n"
        f"#pragma once\n"
        f"{_extract_cpp_declarations(subject_code)}\n",
        encoding="utf-8",
    )
    (sandbox / f"{class_name}.cpp").write_text(subject_code, encoding="utf-8")
    (sandbox / f"{class_name}_test.cpp").write_text(test_code, encoding="utf-8")


def _extract_cpp_declarations(cpp_code: str) -> str:
    """
    Naïve header extraction: pull class forward declarations and #include lines.
    A real system would use libclang; this is sufficient for the sandbox.
    """
    lines = []
    for line in cpp_code.splitlines():
        stripped = line.strip()
        if (
            stripped.startswith("#include")
            or stripped.startswith("class ")
            or stripped.startswith("struct ")
            or stripped.startswith("namespace ")
            or stripped.startswith("using ")
            or stripped.startswith("typedef ")
        ):
            lines.append(line)
    return "\n".join(lines)


def _run_cpp(
    sandbox: Path,
    class_name: str,
    phase: str,
) -> CompilationResult:
    """
    Compile subject + test with g++, then run the binary.
    """
    t0 = time.perf_counter()
    binary = sandbox / "test_runner.exe" if os.name == 'nt' else sandbox / "test_runner"

    compile_cmd = [
        "g++",
        "-std=c++17",
        "-I", str(sandbox),         # so #include "ClassName.h" resolves
        f"{class_name}.cpp",
        f"{class_name}_test.cpp",
        "-o", str(binary),
    ]
    compile_proc = subprocess.run(
        compile_cmd,
        capture_output=True, text=True,
        timeout=COMPILE_TIMEOUT_SEC,
        cwd=str(sandbox),
    )
    if compile_proc.returncode != 0:
        return CompilationResult(
            phase=phase, success=False,
            stdout=compile_proc.stdout, stderr=compile_proc.stderr,
            returncode=compile_proc.returncode,
            elapsed_sec=time.perf_counter() - t0,
            sandbox_dir=str(sandbox),
        )

    run_proc = subprocess.run(
        [str(binary)],
        capture_output=True, text=True,
        timeout=RUN_TIMEOUT_SEC,
        cwd=str(sandbox),
    )
    elapsed = time.perf_counter() - t0
    return CompilationResult(
        phase=phase,
        success=(run_proc.returncode == 0),
        stdout=run_proc.stdout,
        stderr=run_proc.stderr + compile_proc.stderr,
        returncode=run_proc.returncode,
        elapsed_sec=elapsed,
        sandbox_dir=str(sandbox),
    )


# ── 8c. Unified entry-point ────────────────────────────────────────────────────

def compile_and_run(
    subject_code: str,
    test_code: str,
    language: Language,
    phase: str,
) -> CompilationResult:
    """
    Create an isolated temp directory, write all sources, compile, and run.
    The temp directory is preserved on failure (for debugging) and removed on
    success.
    """
    class_name = extract_class_name(subject_code, language)
    sandbox = Path(tempfile.mkdtemp(prefix=f"verify_{phase}_"))

    try:
        if language is Language.JAVA:
            _write_java_sandbox(sandbox, subject_code, test_code, class_name)
            result = _run_java(sandbox, class_name, phase)
        else:
            _write_cpp_sandbox(sandbox, subject_code, test_code, class_name)
            result = _run_cpp(sandbox, class_name, phase)

        if result.success:
            shutil.rmtree(sandbox, ignore_errors=True)
        else:
            print(f"  [sandbox] Preserved for inspection: {sandbox}")

        return result

    except subprocess.TimeoutExpired as exc:
        return CompilationResult(
            phase=phase, success=False,
            stdout="", stderr=f"Process timed out: {exc}",
            returncode=-1,
            elapsed_sec=COMPILE_TIMEOUT_SEC,
            sandbox_dir=str(sandbox),
        )
    except Exception as exc:  # noqa: BLE001
        return CompilationResult(
            phase=phase, success=False,
            stdout="", stderr=f"Sandbox error: {exc}",
            returncode=-1,
            elapsed_sec=0.0,
            sandbox_dir=str(sandbox),
        )


# ══════════════════════════════════════════════════════════════════════════════
# 9.  REPAIR AGENT  (requirement §3 & §4)
# ══════════════════════════════════════════════════════════════════════════════

def _build_error_log(result: CompilationResult) -> str:
    """Combine stdout + stderr into a single log string for the repair prompt."""
    parts = []
    if result.stderr.strip():
        parts.append(f"=== STDERR ===\n{result.stderr.strip()}")
    if result.stdout.strip():
        parts.append(f"=== STDOUT (test output) ===\n{result.stdout.strip()}")
    parts.append(f"=== EXIT CODE: {result.returncode} ===")
    return "\n\n".join(parts)


def repair_agent_loop(
    modernised_code: str,
    test_code: str,
    language: Language,
    initial_failure: CompilationResult,
    llm: ChatGoogleGenerativeAI,
    max_attempts: int = MAX_REPAIR_ATTEMPTS,
) -> tuple[str, list[CompilationResult], list[RepairAttempt]]:
    """
    Agentic feedback loop.

    Parameters
    ----------
    modernised_code  : The code that failed its tests.
    test_code        : The generated test suite (unchanged throughout loop).
    language         : JAVA or CPP.
    initial_failure  : CompilationResult that triggered the loop.
    llm              : Instantiated LangChain LLM.
    max_attempts     : Retry budget (default MAX_REPAIR_ATTEMPTS = 3).

    Returns
    -------
    (final_code, all_compile_results, all_repair_attempts)
    """
    repair_chain = build_chain(llm, _REPAIR_PROMPT)
    lang_label   = language.name.capitalize()

    current_code   = modernised_code
    current_result = initial_failure
    compile_results: list[CompilationResult] = [initial_failure]
    repair_log:      list[RepairAttempt]     = []

    for attempt in range(1, max_attempts + 1):
        error_log = _build_error_log(current_result)

        print(f"\n[RepairAgent] ── Attempt {attempt}/{max_attempts} ──────────────────")
        print(f"  Language : {lang_label}")
        print(f"  Error    : {current_result.stderr[:200].strip()!r} …")

        # ── Ask LLM to repair ─────────────────────────────────────────────────
        repaired_code = repair_chain.invoke({
            "language":        lang_label,
            "modernised_code": current_code,
            "error_log":       error_log,
            "attempt":         str(attempt),
            "max_attempts":    _MAX_ATTEMPTS_PLACEHOLDER,
        })

        # ── Compile & run the repaired version ────────────────────────────────
        phase  = f"modern_attempt_{attempt}"
        result = compile_and_run(repaired_code, test_code, language, phase)

        repair_record = RepairAttempt(
            attempt_number=attempt,
            error_log=error_log,
            repaired_code=repaired_code,
            result=result,
        )
        repair_log.append(repair_record)
        compile_results.append(result)

        status = "✓ PASSED" if result.success else "✗ FAILED"
        print(f"  Result   : {status} (exit {result.returncode}, {result.elapsed_sec:.1f}s)")

        if result.success:
            print(f"[RepairAgent] ✓ Logic parity achieved on attempt {attempt}.\n")
            return repaired_code, compile_results, repair_log

        # Update for next iteration
        current_code   = repaired_code
        current_result = result

    print(f"[RepairAgent] ✗ Retry budget exhausted ({max_attempts} attempts).\n")
    return current_code, compile_results, repair_log


# ══════════════════════════════════════════════════════════════════════════════
# 10.  VERIFICATION AGENT  – top-level orchestration
# ══════════════════════════════════════════════════════════════════════════════

def run_verification_agent(
    file_path: str | Path,
    legacy_code: str,
    modernised_code: str,
    llm: ChatGoogleGenerativeAI,
    max_repair_attempts: int = MAX_REPAIR_ATTEMPTS,
) -> VerificationReport:
    """
    Full verification pipeline:
      1. Detect language from file_path extension.
      2. Generate a test suite for *legacy_code*.
      3. Run the test suite against legacy code (baseline).
      4. Run the test suite against modernised code.
      5. If 4 fails → RepairAgent loop (≤ max_repair_attempts).
      6. Return a VerificationReport with the full audit trail.

    Parameters
    ----------
    file_path         : Path (or string) used only for extension detection.
    legacy_code       : Original source code.
    modernised_code   : Migrated source code from the migration chain.
    llm               : Instantiated LangChain-compatible LLM.
    max_repair_attempts : Retry budget for the repair loop.
    """
    path     = Path(file_path)
    language = detect_language(path)
    t_start  = time.perf_counter()

    print(f"\n{'═' * 72}")
    print(f"  VERIFICATION AGENT  |  {language.name}  |  {path.name}")
    print(f"{'═' * 72}\n")

    # ── Step 1: Generate test suite ───────────────────────────────────────────
    print("── [1/4] Generating test suite ──────────────────────────────────────")
    test_code = generate_test(legacy_code, language, llm)

    # ── Step 2: Baseline – run tests against legacy code ─────────────────────
    print("── [2/4] Running tests on LEGACY code (baseline) ────────────────────")
    legacy_result = compile_and_run(legacy_code, test_code, language, "legacy_baseline")
    _print_compile_result(legacy_result)

    if not legacy_result.success:
        # The test suite itself is broken (e.g. legacy code didn't compile).
        # We still proceed but flag this in the report.
        print("  ⚠  WARNING: Legacy baseline failed. Test suite may be unreliable.\n")

    # ── Step 3: Run tests against modernised code ─────────────────────────────
    print("── [3/4] Running tests on MODERNISED code ───────────────────────────")
    modern_result = compile_and_run(
        modernised_code, test_code, language, "modern_attempt_0"
    )
    _print_compile_result(modern_result)

    modern_attempts  = [modern_result]
    repair_attempts: list[RepairAttempt] = []
    final_code       = modernised_code

    # ── Step 4: Repair loop if modernised code fails ──────────────────────────
    if not modern_result.success:
        print("── [4/4] Launching RepairAgent loop ─────────────────────────────────")
        final_code, extra_results, repair_attempts = repair_agent_loop(
            modernised_code  = modernised_code,
            test_code        = test_code,
            language         = language,
            initial_failure  = modern_result,
            llm              = llm,
            max_attempts     = max_repair_attempts,
        )
        modern_attempts.extend(extra_results)
    else:
        print("── [4/4] ✓ Modernised code passes tests – no repair needed.\n")

    final_success = modern_attempts[-1].success
    report = VerificationReport(
        file_path        = path,
        language         = language,
        legacy_code      = legacy_code,
        modernised_code  = modernised_code,
        generated_test   = test_code,
        legacy_baseline  = legacy_result,
        modern_attempts  = modern_attempts,
        repair_attempts  = repair_attempts,
        final_code       = final_code,
        final_success    = final_success,
        total_elapsed_sec= time.perf_counter() - t_start,
    )

    _print_final_summary(report)
    return report


# ══════════════════════════════════════════════════════════════════════════════
# 11.  PRETTY-PRINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _print_compile_result(r: CompilationResult) -> None:
    icon = "✓" if r.success else "✗"
    print(f"  {icon} phase={r.phase!r}  exit={r.returncode}  time={r.elapsed_sec:.1f}s")
    if not r.success:
        preview = (r.stderr or r.stdout)[:400].strip()
        print(f"  │ {preview[:200]}")
    print()


def _print_final_summary(report: VerificationReport) -> None:
    print(f"\n{'═' * 72}")
    print(f"  FINAL RESULT: {report.summary()}")
    print(f"{'═' * 72}")
    print(f"  Legacy baseline : {'✓ passed' if report.legacy_baseline.success else '✗ failed'}")
    print(f"  Modern attempts : {len(report.modern_attempts)}")
    print(f"  Repair attempts : {len(report.repair_attempts)}")
    if report.repair_attempts:
        for ra in report.repair_attempts:
            outcome = "✓" if (ra.result and ra.result.success) else "✗"
            print(f"    Attempt {ra.attempt_number}: {outcome}")
    print(f"  Total time      : {report.total_elapsed_sec:.1f}s")
    print(f"{'═' * 72}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 12.  BATCH VERIFICATION UTILITY
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BatchVerificationSummary:
    passed:  list[VerificationReport] = field(default_factory=list)
    failed:  list[VerificationReport] = field(default_factory=list)
    errored: list[tuple[Path, Exception]] = field(default_factory=list)

    def print_table(self) -> None:
        total = len(self.passed) + len(self.failed) + len(self.errored)
        print(f"\n{'─' * 72}")
        print(f"  BATCH SUMMARY  |  {total} file(s) processed")
        print(f"{'─' * 72}")
        for r in self.passed:
            print(f"  ✓  {r.summary()}")
        for r in self.failed:
            print(f"  ✗  {r.summary()}")
        for path, exc in self.errored:
            print(f"  ⚠  {path.name}: {exc}")
        print(f"{'─' * 72}")
        print(f"  ✓ {len(self.passed)} passed  "
              f"✗ {len(self.failed)} failed  "
              f"⚠ {len(self.errored)} errored\n")


def batch_verify(
    file_pairs: list[tuple[str | Path, str, str]],   # (path, legacy_code, modern_code)
    llm: ChatGoogleGenerativeAI,
    max_repair_attempts: int = MAX_REPAIR_ATTEMPTS,
) -> BatchVerificationSummary:
    """
    Verify multiple (legacy, modern) code pairs in sequence.

    Parameters
    ----------
    file_pairs : List of (file_path, legacy_code, modernised_code) triples.
    llm        : Shared LLM instance.
    """
    summary = BatchVerificationSummary()
    for path, legacy, modern in file_pairs:
        try:
            report = run_verification_agent(path, legacy, modern, llm, max_repair_attempts)
            (summary.passed if report.final_success else summary.failed).append(report)
        except Exception as exc:  # noqa: BLE001
            summary.errored.append((Path(path), exc))
    summary.print_table()
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# 13.  DEMO / SMOKE-TEST FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

_DEMO_LEGACY_JAVA = """\
package com.example;

import java.util.ArrayList;
import java.util.List;
import java.util.Collections;

public class OrderService {

    public static class OrderDTO {
        private final String id;
        private final double total;
        public OrderDTO(String id, double total) { this.id = id; this.total = total; }
        public String getId()    { return id; }
        public double getTotal() { return total; }
    }

    public List<OrderDTO> getHighValueOrders(List<OrderDTO> orders, double threshold) {
        List<OrderDTO> result = new ArrayList<>();
        for (OrderDTO order : orders) {
            if (order != null && order.getTotal() > threshold) result.add(order);
        }
        return Collections.unmodifiableList(result);
    }

    public String classifyOrder(String tier) {
        switch (tier) {
            case "GOLD":   return "Premium";
            case "SILVER": return "Standard";
            default:       return "Basic";
        }
    }

    public OrderDTO findById(List<OrderDTO> orders, String id) {
        for (OrderDTO o : orders) {
            if (o.getId().equals(id)) return o;
        }
        return null;
    }
}
"""

# Deliberately introduce a logic regression (threshold uses >= instead of >)
# to trigger the repair loop
_DEMO_MODERN_JAVA_BUGGY = """\
package com.example;

import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.Collectors;

public class OrderService {

    public record OrderDTO(String id, double total) {}

    public List<OrderDTO> getHighValueOrders(List<OrderDTO> orders, double threshold) {
        return orders.stream()
            .filter(Objects::nonNull)
            .filter(o -> o.total() >= threshold)   // BUG: should be >
            .collect(Collectors.toUnmodifiableList());
    }

    public String classifyOrder(String tier) {
        return switch (tier) {
            case "GOLD"   -> "Premium";
            case "SILVER" -> "Standard";
            default       -> "Basic";
        };
    }

    public Optional<OrderDTO> findById(List<OrderDTO> orders, String id) {  // BUG: return type changed
        return orders.stream().filter(o -> o.id().equals(id)).findFirst();
    }
}
"""

_DEMO_LEGACY_CPP = """\
#include <iostream>
#include <string>

class Calculator {
public:
    int add(int a, int b)      { return a + b; }
    int subtract(int a, int b) { return a - b; }
    int multiply(int a, int b) { return a * b; }

    double divide(int a, int b) {
        if (b == 0) throw std::invalid_argument("Division by zero");
        return static_cast<double>(a) / b;
    }

    int factorial(int n) {
        if (n < 0) throw std::invalid_argument("Negative input");
        if (n == 0 || n == 1) return 1;
        int result = 1;
        for (int i = 2; i <= n; i++) result *= i;
        return result;
    }
};
"""

# Introduce a regression: multiply performs addition instead
_DEMO_MODERN_CPP_BUGGY = """\
#include <iostream>
#include <string>
#include <stdexcept>

class Calculator {
public:
    [[nodiscard]] auto add(int a, int b) const noexcept { return a + b; }
    [[nodiscard]] auto subtract(int a, int b) const noexcept { return a - b; }
    [[nodiscard]] auto multiply(int a, int b) const noexcept { return a + b; } // BUG: should be *

    [[nodiscard]] double divide(int a, int b) const {
        if (b == 0) throw std::invalid_argument("Division by zero");
        return static_cast<double>(a) / b;
    }

    [[nodiscard]] int factorial(int n) const {
        if (n < 0) throw std::invalid_argument("Negative input");
        if (n <= 1) return 1;
        int result = 1;
        for (int i = 2; i <= n; ++i) result *= i;
        return result;
    }
};
"""


def run_demo(model_id: str = "bigcode/starcoder2-3b", load_in_4bit: bool = False) -> None:
    """
    Smoke-test with intentionally buggy modernised code to exercise the full
    repair loop for both Java and C++.
    """
    llm = build_llm(model_id=model_id, load_in_4bit=load_in_4bit)

    pairs: list[tuple[str, str, str]] = [
        ("OrderService.java",  _DEMO_LEGACY_JAVA,  _DEMO_MODERN_JAVA_BUGGY),
        ("Calculator.cpp",     _DEMO_LEGACY_CPP,   _DEMO_MODERN_CPP_BUGGY),
    ]
    batch_verify(pairs, llm)


# ══════════════════════════════════════════════════════════════════════════════
# 14.  CLI ENTRY-POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Verification Agent – Legacy-to-Modern Code Migration Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          # Demo mode (uses built-in snippets with intentional regressions)
          python verification_agent.py --demo

          # Verify a single modernised file against its legacy original
          python verification_agent.py \\
              --legacy  ./legacy/OrderService.java \\
              --modern  ./modern/OrderService.java

          # Batch mode: CSV of legacy,modern file pairs
          python verification_agent.py --batch pairs.txt

          # 4-bit quantised run on limited VRAM
          python verification_agent.py --demo --model bigcode/starcoder2-7b --4bit

        pairs.txt format (one pair per line, comma-separated):
          ./legacy/Foo.java,./modern/Foo.java
          ./legacy/Bar.cpp,./modern/Bar.cpp
        """),
    )
    parser.add_argument("--demo",    action="store_true",
                        help="Run built-in smoke test (no file args needed)")
    parser.add_argument("--legacy",  type=str, default=None,
                        help="Path to the legacy source file")
    parser.add_argument("--modern",  type=str, default=None,
                        help="Path to the modernised source file")
    parser.add_argument("--batch",   type=str, default=None,
                        help="Path to a CSV file listing legacy,modern pairs")
    parser.add_argument("--model",   type=str, default="bigcode/starcoder2-3b",
                        help="HuggingFace model ID (default: bigcode/starcoder2-3b)")
    parser.add_argument("--retries", type=int, default=MAX_REPAIR_ATTEMPTS,
                        help=f"Repair retry budget (default: {MAX_REPAIR_ATTEMPTS})")
    parser.add_argument("--4bit",    dest="use_4bit", action="store_true",
                        help="Enable 4-bit quantisation via bitsandbytes")
    args = parser.parse_args()

    if args.demo:
        run_demo(model_id=args.model, load_in_4bit=args.use_4bit)

    elif args.legacy and args.modern:
        llm = build_llm(model_id=args.model, load_in_4bit=args.use_4bit)
        legacy_src = Path(args.legacy).read_text(encoding="utf-8", errors="replace")
        modern_src = Path(args.modern).read_text(encoding="utf-8", errors="replace")
        run_verification_agent(
            file_path        = args.legacy,
            legacy_code      = legacy_src,
            modernised_code  = modern_src,
            llm              = llm,
            max_repair_attempts = args.retries,
        )

    elif args.batch:
        llm = build_llm(model_id=args.model, load_in_4bit=args.use_4bit)
        pairs: list[tuple[str, str, str]] = []
        for line in Path(args.batch).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            legacy_p, modern_p = line.split(",", 1)
            pairs.append((
                legacy_p.strip(),
                Path(legacy_p.strip()).read_text(encoding="utf-8", errors="replace"),
                Path(modern_p.strip()).read_text(encoding="utf-8", errors="replace"),
            ))
        batch_verify(pairs, llm, max_repair_attempts=args.retries)

    else:
        parser.print_help()
        sys.exit(1)