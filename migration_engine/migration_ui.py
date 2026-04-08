import streamlit as st
import requests
import json
import asyncio
import websockets
import time
import os
API_BASE_URL = "http://localhost:8000"
WS_BASE_URL = "ws://localhost:8000"

st.set_page_config(layout="wide", page_title="Legacy-to-Modern Code Migration Engine")

st.title("🚀 Legacy-to-Modern Code Migration Engine")

tabs = st.tabs(["1. Ingestion", "2. Migration", "3. Verification"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: Ingestion
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.header("🗄️ Repository Ingestion")
    st.markdown("Index a local repository of legacy Java/C++ code into the FAISS vector database.")
    
    repo_path = st.text_input("Local Repository Path", value="./legacy_repo")
    
    if st.button("Start Ingestion"):
        with st.spinner(f"Triggering ingestion for {repo_path}..."):
            try:
                resp = requests.post(f"{API_BASE_URL}/ingest", json={"directory": repo_path})
                if resp.status_code == 202:
                    job = resp.json()
                    job_id = job["job_id"]
                    st.success(f"Ingestion job started! Job ID: {job_id}")
                    
                    progress_placeholder = st.empty()
                    while True:
                        status_resp = requests.get(f"{API_BASE_URL}/ingest/{job_id}")
                        if status_resp.status_code == 200:
                            s = status_resp.json()
                            if s["status"] == "running":
                                progress_placeholder.info(f"Running... Found {s['files_found']} files.")
                            elif s["status"] == "done":
                                progress_placeholder.success(f"Done in {s['elapsed_sec']:.1f}s! Vectors indexed: {s['vectors']}. Chunks: {s['chunks']}")
                                break
                            elif s["status"] == "error":
                                progress_placeholder.error(f"Error: {s['error']}")
                                break
                            time.sleep(1)
                        else:
                            progress_placeholder.error("Failed to poll status.")
                            break
                else:
                    st.error(f"Failed to start ingestion: {resp.text}")
            except Exception as e:
                st.error(f"Cannot connect to backend: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: Migration
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.header("✨ Code Migration")
    # Load and embed the Stitch-designed HTML UI
    html_path = os.path.join(os.path.dirname(__file__), "..", "ui_assets", "MigrationEngineLanding.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
    except FileNotFoundError:
        html_content = "<p>Migration UI not found.</p>"
    st.components.v1.html(html_content, height=800, scrolling=True)

    # Preserve original migration functionality below the embedded UI
    file_name = st.text_input("File Name (e.g., OrderService.java)", value="OrderService.java")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Legacy Code")
        legacy_code = st.text_area("Paste legacy code here:", height=500, key="legacy_code_input")
        
    with col2:
        st.subheader("Modernised Code")
        modern_code_placeholder = st.empty()
        
    st.session_state.setdefault("modern_code", "")
    
    async def migrate_stream(file_path: str, code: str):
        try:
            async with websockets.connect(f"{WS_BASE_URL}/ws/migrate") as ws:
                req = {
                    "file_path": file_path,
                    "legacy_code": code,
                    "faiss_top_k": 4
                }
                await ws.send(json.dumps(req))
                
                full_code = ""
                while True:
                    msg = await ws.recv()
                    data = json.loads(msg)
                    msg_type = data.get("type")
                    
                    if msg_type == "status":
                        st.toast(data["data"])
                    elif msg_type == "token":
                        token = str(data["data"])
                        full_code += token
                        modern_code_placeholder.code(full_code, language="java" if file_path.endswith(".java") else "cpp")
                    elif msg_type == "done":
                        full_code = data["data"]
                        st.session_state["modern_code"] = full_code
                        modern_code_placeholder.code(full_code, language="java" if file_path.endswith(".java") else "cpp")
                        st.success("Migration Complete!")
                        break
                    elif msg_type == "error":
                        st.error(f"Error: {data['data']}")
                        break
        except Exception as e:
            st.error(f"WebSocket error: {e}")

    if st.button("Migrate Code"):
        if not legacy_code.strip():
            st.warning("Please provide legacy code.")
        else:
            modern_code_placeholder.info("Generating modernised code...")
            asyncio.run(migrate_stream(file_name, legacy_code))
            
    # Always display modern code if already generated in session
    if st.session_state["modern_code"] and not modern_code_placeholder.is_empty:
        modern_code_placeholder.code(st.session_state["modern_code"], language="java" if file_name.endswith(".java") else "cpp")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: Verification
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.header("✅ Agentic Verification")
    st.markdown("Run the Verification Agent to compile and run tests against the legacy and modernised code. It will auto-repair regressions using LLMs.")
    
    vf_col1, vf_col2 = st.columns(2)
    with vf_col1:
        v_file_name = st.text_input("File Name for Verification", value=file_name)
        v_legacy = st.text_area("Legacy Code", value=legacy_code if 'legacy_code_input' not in st.session_state else st.session_state.legacy_code_input, height=300)
    with vf_col2:
        max_repairs = st.slider("Max Repair Loops", 0, 5, 3)
        v_modern = st.text_area("Modernised Code", value=st.session_state.get("modern_code", ""), height=300)
        
    if st.button("Run Verification Agent"):
        if not v_legacy.strip() or not v_modern.strip():
            st.warning("Provide both legacy and modernised code.")
        else:
            with st.spinner("Compiling and running agentic loop (this may take a while)..."):
                try:
                    resp = requests.post(f"{API_BASE_URL}/verify", json={
                        "file_path": v_file_name,
                        "legacy_code": v_legacy,
                        "modern_code": v_modern,
                        "max_repairs": max_repairs
                    }, timeout=300)
                    
                    if resp.status_code == 200:
                        report = resp.json()
                        st.divider()
                        
                        r_col1, r_col2 = st.columns(2)
                        with r_col1:
                            if report["trust_score"]:
                                st.success("### 🎉 VERIFICATION PASSED")
                            else:
                                st.error("### ❌ VERIFICATION FAILED")
                            
                            st.write(f"**Legacy Baseline Passed:** {report['legacy_baseline']}")
                            st.write(f"**Repair Attempts Used:** {report['repair_attempts']}")
                            st.write(f"**Time Elapsed:** {report['elapsed_sec']:.1f}s")
                            
                        with r_col2:
                            st.subheader("Final Code")
                            st.code(report["final_code"], language="java" if v_file_name.endswith(".java") else "cpp")
                            
                        st.subheader("Compilation/Test Output (STDOUT)")
                        st.text(report["stdout_log"])
                        st.subheader("Error Output (STDERR)")
                        st.text(report["stderr_log"])
                    else:
                        st.error(f"Verification Failed: {resp.text}")
                except Exception as e:
                    st.error(f"Cannot connect to backend: {e}")