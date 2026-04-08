# Legacy-to-Modern Code Migration Engine

An autonomous, agentic system designed to securely ingest, migrate, and verify legacy C++ and Java codebases into their modern equivalents.

## Architecture Overview

The system consists of several powerful components working in tandem:

1. **Ingestion Engine (`ingest_codebase.py`)**: 
   Scans a legacy repository, parses `.java` and `.cpp` files into syntactic chunks (using `tree-sitter`), embeds them using a local HuggingFace sentence-transformer (`all-MiniLM-L6-v2`), and stores them in a highly-optimised local FAISS vector database.

2. **Migration Chain (`migration_chain.py`)**: 
   A LangChain pipeline that retrieves context from the FAISS index and streams the data directly into a local instance of StarCoder2 via HuggingFace. It strictly enforces modernisation rules (like C++ RAII guidelines and Java Records/Streams) ensuring the resulting code remains identical in public signature but modern in implementation.

3. **Verification Agent (`verification_agent.py`)**: 
   A feedback-driven agent that prevents regressions. It dynamically writes unit tests for the legacy code, tests the legacy baseline within a Sandbox, and then tests the modernised code. If tests fail, it feeds compiler/test-runner logs back into the LLM up to 3 times to achieve **logical parity**.

4. **Review Station (`migration_api.py` & `migration_ui.py`)**: 
   A fast REST/WebSocket API (FastAPI) and an interactive frontend dashboard (Streamlit) providing a seamless UI for users to coordinate the ingestion, real-time migration stream, and agentic validation.

---

## Local Environment Prerequisites

This engine relies entirely on local models to prevent data exfiltration. Ensure your system meets the following requirements:

- **Python**: Version 3.10 or higher.
- **Java Verification**: 
  - `javac` and `java` commands must be on your system `PATH` (JDK >= 17 is recommended for modern features). 
  - Requires `junit-platform-console-standalone-1.10.2.jar` located at `/opt/junit/` (or specify path via `JUNIT_JAR` env variable).
- **C++ Verification**: 
  - `g++` compiler (must support C++17) available on your system `PATH`.
  - GoogleTest headers and libraries installed (typically at `/usr/local/include` and `/usr/local/lib`, or specify vars `GTEST_INCLUDE`/`GTEST_LIB`).
- **Hardware (Optional but Recommended)**: A dedicated GPU with 16GB+ VRAM for running the local StarCoder2 model quickly.

---

## Setup / Installation

1. **Clone the repository** and navigate to the project directory.

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: This downloads PyTorch and StarCoder2, which require a substantial amount of bandwidth and storage (~10-20+ GB).)*

---

## Operating the Review Station UI

To use the system, you must start both the backend API and the frontend dashboard.

**Step 1. Start the API Server**
Open a terminal and run:
```bash
python -m uvicorn Migration.migration_api:app --reload --port 8000
```
This will load the heavy LLMs into memory (taking ~1-3 minutes). Wait until the terminal says the server has booted.

**Step 2. Start the Streamlit App**
Open a second terminal and run:
```bash
python -m streamlit run Migration/migration_ui.py --server.port 8501
```

**Step 3. Using the Web Interface**
Access the UI in your browser (usually `http://localhost:8501`). The process flows through 3 tabs:

1. **Tab 1 - Ingestion**: 
   Enter the absolute or relative path to your legacy repository folder. Click "Start Ingestion". The backend will build the FAISS index. You only need to do this once per repository.
   
2. **Tab 2 - Migration**: 
   Provide a file name (e.g. `LegacyApp.cpp`) and paste the legacy content into the left editor. Click "Migrate Code". The UI will open a WebSocket and stream the modernised code token-by-token straight into the right panel.

3. **Tab 3 - Verification**: 
   Once your code is modernised, switch to the Verification tab. Make sure the legacy and modernised code boxes are filled. Adjust the "Max Repair Loops" slider to your preference (default: 3). Click **Run Verification Agent**. 
   The system will automatically spawn GoogleTest/JUnit environments in the background, compile the code, fix errors dynamically, and report the **Trust Score** and Final Output. Have confidence that your migrated code works identical to the original!
