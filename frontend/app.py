"""ChatGPT-style conversational frontend for the Schema-Adaptive NL-to-MongoDB RAG system.

Run from the project root:

    .venv\\Scripts\\python.exe -m streamlit run frontend/app.py

The app imports the backend query modules directly (in-process), so only one
server needs to be running.  Ollama and MongoDB must be started separately.

Design
------
A single-page, ChatGPT-inspired conversational interface built on Streamlit:

* Landing screen (no messages yet): centred welcome message, example query
  cards, and the chat input at the bottom.
* After the first message: a conversational thread with user bubbles (right)
  and assistant bubbles (left), each assistant message showing a short
  explanation, the generated query in a copyable code block, real execution
  results in a table, record count, execution time and per-stage status chips.
* A collapsible left sidebar (Streamlit's native sidebar) with the app name,
  New Chat, recent conversation history, a database selector, Schema Explorer,
  Schema Evolution, Evaluation Metrics and Settings/About.

The existing backend modules are reused unchanged:
  backend/query/query_generator.py   - schema-aware RAG + Ollama + validation
  backend/query/query_executor.py    - read-only MongoDB execution
  backend/query/query_validator.py   - filter safety validation
  backend/query/llm_client.py        - local Ollama client
  backend/database/mongodb.py        - MongoDB connection
  backend/database/cassandra.py      - Cassandra connection (integration exists)
  backend/query/cassandra_*.py       - Cassandra CQL generation/validation/exec
  backend/rag/schema_retriever.py    - ChromaDB schema retrieval
  backend/schema/*.py                - schema extraction / monitor / comparator
  backend/evaluation/*.py            - Recall@K and query-generation metrics
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure the project root (parent of frontend/) is on the import path so
# ``backend.*`` modules resolve whether streamlit is launched from the root
# or from the frontend/ folder.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st  # noqa: E402
from streamlit.components.v1 import html as components_html  # noqa: E402

# ---------------------------------------------------------------------------
# Backend modules (existing implementations, reused unchanged).
# ---------------------------------------------------------------------------
from backend.query import llm_client  # noqa: E402
from backend.query.query_generator import (  # noqa: E402
    generate_filter_with_metadata,
    QueryGenerationError,
)
from backend.query.query_executor import execute_filter  # noqa: E402
from backend.database.mongodb import get_database, test_connection as test_mongodb  # noqa: E402
from backend.database.cassandra import (  # noqa: E402
    test_connection as test_cassandra_connection,
)
from backend.query.cassandra_generator import (  # noqa: E402
    generate_cql_with_metadata,
    CQLGenerationError,
)
from backend.query.cassandra_executor import execute_cql  # noqa: E402
from backend.rag.schema_retriever import (  # noqa: E402
    load_latest_schema,
    index_schema,
    retrieve_schema,
)
from backend.schema.schema_extractor import (  # noqa: E402
    extract_collection_schema,
    save_schema_version,
)
from backend.schema.schema_monitor import get_latest_snapshot  # noqa: E402
from backend.schema.schema_comparator import load_schema, compare_schemas  # noqa: E402
from backend.evaluation.test_query_generation import (  # noqa: E402
    GEN_CASES as QUERY_GEN_TEST_CASES,
    evaluate_query_generation,
)
from backend.evaluation.test_schema_retrieval import (  # noqa: E402
    TEST_CASES as RETRIEVAL_TEST_CASES,
    evaluate_recall_at_k,
)

COLLECTION_NAME = "students"
SCHEMA_DIR = os.path.join(ROOT, "schema_versions")
APP_NAME = "NoSQL Assistant"
APP_TAGLINE = "Schema-adaptive natural-language to NoSQL queries"

# ---------------------------------------------------------------------------
# Example suggestions shown on the landing screen.
# ---------------------------------------------------------------------------
EXAMPLE_QUERIES = [
    "Find all students from Pune.",
    "Show students whose GPA is greater than 8.",
    "Find students who know Python.",
    "Count students department-wise.",
    "Find students enrolled in a particular course.",
]

# ---------------------------------------------------------------------------
# Custom CSS: dark navy + deep purple + neon cyan AI SaaS look.
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

:root{
  --bg:#0b1021;
  --surface:#141b2d;
  --surface-hover:#1f2a44;
  --border:#2d3a59;
  --text:#f8fafc;
  --muted:#94a3b8;
  --purple:#6366f1;
  --purple-dark:#4f46e5;
  --purple-glow:#818cf8;
  --cyan:#22d3ee;
  --cyan-dark:#0891b2;
  --green:#34d399;
  --red:#f87171;
  --amber:#fbbf24;
}
html, body, [data-testid="stAppViewContainer"], .stApp {
  background: var(--bg) !important;
  color: var(--text);
  font-family: 'Inter', sans-serif;
}
.block-container{
  padding-top: 1.1rem;
  padding-bottom: 7.5rem;   /* keep room for the input bar */
  max-width: 1180px;
  padding-left: 1rem;
  padding-right: 1rem;
}

/* Hide Streamlit chrome we don't want. */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {display: none !important;}
.stDeployButton {display: none !important;}

/* Sidebar: dark, collapsible (native Streamlit collapse arrow). */
section[data-testid="stSidebar"]{
  background: #0f172a !important;
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stButton > button{
  width: 100%;
  justify-content: flex-start;
  text-align: left;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  padding: 0.6rem 0.85rem;
  margin-bottom: 0.5rem;
  font-size: 0.9rem;
  transition: all 0.15s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover{
  border-color: var(--purple);
  background: #1e293b;
  color: var(--purple-glow);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]{
  background: var(--purple);
  border-color: var(--purple);
  color: #ffffff;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover{
  background: var(--purple-dark);
  border-color: var(--purple-dark);
}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3{
  color: var(--text);
  font-size: 1rem;
  margin: 1.2rem 0.5rem 0.5rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  opacity: 0.8;
}
.sidebar-brand{
  padding: 0.5rem 0.75rem 1rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.75rem;
}
.sidebar-brand .brand-name{
  font-weight: 700;
  font-size: 1.25rem;
  letter-spacing: -0.02em;
  background: linear-gradient(90deg, var(--purple), var(--cyan));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.sidebar-brand .brand-tag{
  font-size: 0.75rem;
  color: var(--muted);
  margin-top: 0.15rem;
}

/* Welcome / landing screen. */
.welcome{
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 4rem 1rem 2rem;
}
.welcome h1{
  font-size: 2rem;
  margin: 0 0 0.5rem;
  letter-spacing: -0.03em;
  background: linear-gradient(90deg, var(--purple), var(--cyan));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.welcome p{
  color: var(--muted);
  font-size: 1.05rem;
  margin: 0 0 2.2rem;
  max-width: 560px;
}
.examples-label{
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--muted);
  text-align: center;
  margin-bottom: 1rem;
}

/* Chat bubbles. */
.stChatMessage{
  margin: 0 0 1.1rem;
  border-radius: 12px;
}
.stChatMessage .stMarkdown, .stChatMessage p, .stChatMessage div{
  font-family: 'Inter', sans-serif;
}
.bubble-text{
  line-height: 1.55;
  color: var(--text);
  font-size: 0.95rem;
}
.bubble-text a{ color: var(--cyan); }

/* Status chips. */
.chip{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 12px;
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.05em;
  margin: 2px 6px 2px 0;
  border: 1px solid transparent;
  text-transform: uppercase;
}
.chiprow{ margin: 7px 0 2px; }
.chip-ok{ background: rgba(52,211,153,0.16); color: var(--green); border-color: rgba(52,211,153,0.35); }
.chip-err{ background: rgba(248,113,113,0.16); color: var(--red); border-color: rgba(248,113,113,0.35); }
.chip-blk{ background: rgba(251,191,36,0.16); color: var(--amber); border-color: rgba(251,191,36,0.35); }
.chip-run{ background: rgba(34,211,238,0.16); color: var(--cyan); border-color: rgba(34,211,238,0.35); }
.chip-idle{ background: rgba(148,163,184,0.12); color: var(--muted); border-color: rgba(148,163,184,0.25); }
.chip-db{ background: rgba(99,102,241,0.16); color: var(--purple-glow); border-color: rgba(99,102,241,0.35); }

/* Code block + copy area. */
.code-wrap{ border: 1px solid var(--border); border-radius: 10px; background: #0f172a; overflow: hidden; margin: 6px 0 10px; display: flex; flex-direction: column; }
.code-wrap pre{ margin: 0; font-size: 12.5px; line-height: 1.45; }
.meta-caption{
  font-size: 12px;
  color: var(--muted);
  margin: 4px 0 8px;
  display: flex;
  gap: 14px;
  align-items: center;
}
.result-empty{
  color: var(--muted);
  font-size: 0.9rem;
  padding: 10px 0;
}

/* Chat input bar: keep it rounded and themed. */
.stChatInput > div{
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  background: var(--surface) !important;
}
.stChatInput input, .stChatInput textarea{
  color: var(--text) !important;
  background: transparent !important;
}
.stChatInput button{
  background: var(--purple) !important;
  border-color: var(--purple) !important;
  color: #fff !important;
}
.stChatInput button:hover{
  background: var(--purple-dark) !important;
  border-color: var(--purple-dark) !important;
}

/* Dataframe polish. */
.stDataFrame{ border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }

/* Info / error boxes inside bubbles. */
.stAlert{border-radius: 8px; font-size: 0.9rem;}

/* Responsive: stack example cards on narrow screens. */
@media (max-width: 720px){
  .block-container{ padding-left: 0.6rem; padding-right: 0.6rem; }
  .welcome h1{ font-size: 1.6rem; }
}
</style>
"""

# ---------------------------------------------------------------------------
# Session-state helpers.
# ---------------------------------------------------------------------------
def _new_user_message(question: str) -> Dict[str, Any]:
    return {
        "role": "user",
        "content": question,
        "time": time.strftime("%H:%M"),
    }


def _new_assistant_message(
    question: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "role": "assistant",
        "content": result.get("explanation", ""),
        "time": time.strftime("%H:%M"),
        "question": question,
        "database": result.get("database"),
        "explanation": result.get("explanation", ""),
        "filter": result.get("filter"),
        "filter_json": result.get("filter_json", ""),
        "error": result.get("error"),
        "raw_response": result.get("raw_response", ""),
        "records": result.get("records", []),
        "exec_meta": result.get("exec_meta"),
        "record_count": result.get("record_count", 0),
        "retrieved_fields": result.get("retrieved_fields", []),
        "model": result.get("model", llm_client.MODEL_NAME),
        "schema_version": result.get("schema_version", "latest"),
        "stages": result.get("stages", {}),
        "retrieval_status": result.get("stages", {}).get("retrieval", "idle"),
        "generation_status": result.get("stages", {}).get("generation", "idle"),
        "validation_status": result.get("stages", {}).get("validation", "idle"),
        "execution_status": result.get("stages", {}).get("execution", "idle"),
    }


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"]: List[Dict[str, Any]] = []
    if "conversations" not in st.session_state:
        st.session_state["conversations"]: Dict[str, List[Dict[str, Any]]] = {}
    if "current_conversation_id" not in st.session_state:
        st.session_state["current_conversation_id"] = _new_conversation_id()
        st.session_state["conversations"][
            st.session_state["current_conversation_id"]
        ] = []
    if "selected_db" not in st.session_state:
        st.session_state["selected_db"] = "MongoDB"
    if "pending_question" not in st.session_state:
        st.session_state["pending_question"] = None


def _new_conversation_id() -> str:
    return f"conv_{int(time.time() * 1000)}"


def _current_messages() -> List[Dict[str, Any]]:
    cid = st.session_state.get("current_conversation_id")
    convs = st.session_state.get("conversations", {})
    if cid and cid in convs:
        return convs[cid]
    return st.session_state.get("messages", [])


def _set_current_messages(messages: List[Dict[str, Any]]) -> None:
    cid = st.session_state.get("current_conversation_id")
    st.session_state["conversations"][cid] = messages
    st.session_state["messages"] = messages


# ---------------------------------------------------------------------------
# Backend status checks.
# ---------------------------------------------------------------------------
def check_ollama_status() -> Tuple[bool, str]:
    try:
        if llm_client.is_available():
            return True, f"Ollama reachable (model: {llm_client.MODEL_NAME})"
        return False, "Ollama /api/tags did not respond."
    except Exception as exc:  # pragma: no cover - env dependent
        return False, f"Ollama unavailable: {exc}"


def check_mongodb_status() -> Tuple[bool, str]:
    try:
        db = get_database()
        db.command("ping")
        return True, f"Connected to MongoDB ({db.name})."
    except Exception as exc:  # pragma: no cover - env dependent
        return False, f"MongoDB unavailable: {exc}"


def check_cassandra_status() -> Tuple[bool, str]:
    """Lazy, user-initiated Cassandra check.

    Initialising the Cassandra driver calls ``gevent.monkey.patch_all()``,
    which can disturb Streamlit's event loop, so we intentionally do NOT run
    this on every render.  It is only invoked when the user explicitly asks.
    """
    try:
        test_cassandra_connection()
        return True, "Connected to Cassandra."
    except Exception as exc:  # pragma: no cover - env dependent
        return False, f"Cassandra unavailable: {exc}"


# ---------------------------------------------------------------------------
# Pipeline orchestration (reuses existing backend modules).
# ---------------------------------------------------------------------------
def _stage_label(stage: str) -> str:
    return {
        "retrieval": "Retrieval",
        "generation": "Query generation",
        "validation": "Validation",
        "execution": "Execution",
    }.get(stage, stage)


def _chip_css(status: str) -> str:
    return {
        "ok": "chip-ok",
        "error": "chip-err",
        "blocked": "chip-blk",
        "running": "chip-run",
        "idle": "chip-idle",
    }.get(status, "chip-idle")


def run_pipeline(question: str, db: str) -> Dict[str, Any]:
    """Run the full NL -> query -> execute pipeline.

    Reuses the existing backend modules.  Returns a result dict describing
    every stage so the UI can render honest status (never fabricated results).
    """
    stages = {
        "retrieval": "idle",
        "generation": "idle",
        "validation": "idle",
        "execution": "idle",
    }
    result: Dict[str, Any] = {
        "question": question,
        "database": db,
        "stages": stages,
        "explanation": "",
        "filter": None,
        "filter_json": "",
        "error": None,
        "raw_response": "",
        "records": [],
        "exec_meta": None,
        "record_count": 0,
        "retrieved_fields": [],
        "model": llm_client.MODEL_NAME,
        "schema_version": "latest",
    }

    def fail(stage: str, message: str) -> Dict[str, Any]:
        stages[stage] = "error"
        result["error"] = message
        result["explanation"] = (
            f"I wasn't able to answer that. {message}" if message else "I wasn't able to answer that."
        )
        # Mark any still-running stages as errored.
        for s in stages:
            if stages[s] == "running":
                stages[s] = "error"
        return result

    try:
        # --- Ollama must be reachable before anything else. ---
        if not llm_client.is_available():
            return fail(
                "generation",
                "Ollama is not reachable. Start Ollama (`ollama serve`) and make sure "
                f"the model `{llm_client.MODEL_NAME}` is installed (`ollama list`).",
            )

        # --- Generation (includes schema retrieval + validation internally). ---
        stages["retrieval"] = "running"
        stages["generation"] = "running"
        try:
            generated = generate_filter_with_metadata(question)
        except QueryGenerationError as exc:
            stages["retrieval"] = "error"
            stages["generation"] = "error"
            stages["validation"] = "error"
            return fail("generation", str(exc))

        retrieved = generated.get("retrieved_fields", []) or []
        result["retrieved_fields"] = retrieved
        result["model"] = generated.get("model", llm_client.MODEL_NAME)
        result["schema_version"] = generated.get("schema_version", "latest")
        result["raw_response"] = generated.get("raw_response", "")
        stages["retrieval"] = "ok" if retrieved else "blocked"

        filter_dict = generated.get("filter")
        gen_error = generated.get("error")
        if gen_error or filter_dict is None:
            stages["generation"] = "error"
            stages["validation"] = "blocked"
            msg = gen_error or "No query filter was produced."
            result["error"] = msg
            result["explanation"] = (
                "I couldn't generate a valid query for that question. "
                f"Reason: {msg}"
            )
            return result  # validation already marked blocked; generation error

        stages["generation"] = "ok"
        stages["validation"] = "ok"
        result["filter"] = filter_dict
        result["filter_json"] = json.dumps(filter_dict, indent=2)

        # --- Database execution (real read-only query). ---
        stages["execution"] = "running"
        try:
            if db == "Cassandra":
                cql_result = generate_cql_with_metadata(question)
                if cql_result.get("error") or not cql_result.get("cql"):
                    stages["execution"] = "error"
                    result["error"] = (
                        cql_result.get("error") or "No CQL statement produced."
                    )
                    result["explanation"] = (
                        "I couldn't generate a Cassandra query for that question. "
                        f"Reason: {result['error']}"
                    )
                    return result
                records, meta = execute_cql(cql_result["cql"])
                result["database"] = f"Cassandra ({meta.get('keyspace','college_db')})"
            else:
                records, meta = execute_filter(filter_dict)
                result["database"] = f"MongoDB ({get_database().name}.{COLLECTION_NAME})"
        except (CQLGenerationError, Exception) as exc:  # execution failure
            stages["execution"] = "error"
            result["error"] = str(exc)
            result["explanation"] = (
                "The query was generated but failed to execute against the database. "
                f"Reason: {exc}"
            )
            return result

        stages["execution"] = "ok"
        result["records"] = records
        result["exec_meta"] = meta
        result["record_count"] = len(records)
        result["explanation"] = _explain_filter(filter_dict, len(records))
        return result

    except QueryGenerationError as exc:
        return fail("generation", str(exc))
    except Exception as exc:  # pragma: no cover - defensive
        return fail("execution", f"Unexpected pipeline error: {exc}")


def _explain_filter(filter_dict: Dict[str, Any], record_count: int) -> str:
    """Turn a MongoDB filter into a short plain-English sentence (no extra LLM call)."""
    op_label = {
        "$gt": "greater than",
        "$gte": "at least",
        "$lt": "less than",
        "$lte": "at most",
        "$eq": "equals",
        "$ne": "not equal to",
        "$in": "one of",
        "$nin": "not one of",
        "$exists": "has",
        "$regex": "matches",
    }
    parts: List[str] = []
    for field, cond in filter_dict.items():
        if field in ("$and", "$or"):
            continue
        if isinstance(cond, dict):
            for op, val in cond.items():
                parts.append(f"{field} {op_label.get(op, op)} {val}")
        else:
            parts.append(f"{field} equals {cond}")
    body = " and ".join(parts) if parts else "your request"
    if record_count == 0:
        return f"No records matched: {body}."
    return f"Found {record_count} student(s) matching: {body}."


# ---------------------------------------------------------------------------
# Message rendering.
# ---------------------------------------------------------------------------
def copy_button(text: str, key: str, label: str = "Copy query") -> None:
    """Render a small button that copies ``text`` to the clipboard via JS."""
    safe = json.dumps(text)
    func = "cp" + key.replace("-", "_")
    btn_id = "cpbtn-" + key
    html = (
        '<button id="' + btn_id + '" onclick="' + func + '()" '
        'style="background:var(--purple);color:#fff;border:none;border-radius:6px;'
        'padding:6px 12px;font-size:12px;cursor:pointer;font-family:inherit;'
        'box-shadow:0 1px 2px rgba(0,0,0,0.3);">' + label + "</button>"
        "<script>"
        "function " + func + "(){"
        "navigator.clipboard.writeText(" + safe + ").then(function(){"
        "var b=document.getElementById('" + btn_id + "');"
        "var old=b.textContent; b.textContent='Copied!';"
        "setTimeout(function(){b.textContent=old;}, 1000);"
        "});"
        "}"
        "</script>"
    )
    components_html(html, height=44)


def render_code_with_copy(code_text: str, key: str) -> None:
    c1, c2 = st.columns([6, 1])
    with c1:
        st.code(code_text, language="json")
    with c2:
        copy_button(code_text, key=f"copy_{key}")


def status_chips(result: Dict[str, Any]) -> None:
    stages = result.get("stages", {})
    database = result.get("database", "—")
    bits = [
        f"<span class='chip chip-db'>DB: {database}</span>",
    ]
    for stage in ("retrieval", "generation", "validation", "execution"):
        status = stages.get(stage, "idle")
        bits.append(
            f"<span class='chip {_chip_css(status)}'>"
            f"{_stage_label(stage)}: {status}</span>"
        )
    st.markdown(f"<div class='chiprow'>{''.join(bits)}</div>", unsafe_allow_html=True)


def render_assistant_message(msg: Dict[str, Any], idx: int) -> None:
    """Render one assistant (AI) bubble."""
    # Short natural-language explanation.
    if msg.get("content"):
        st.markdown(f"<div class='bubble-text'>{msg['content']}</div>", unsafe_allow_html=True)

    # Error (pipeline stage failed) — honest, never fabricated.
    if msg.get("error") and not msg.get("filter"):
        st.error(msg["error"])
        status_chips(msg)
        return

    # Generated query (copyable code block).
    if msg.get("filter_json"):
        st.markdown("**Generated query**")
        render_code_with_copy(msg["filter_json"], key=f"qcode_{idx}")

    # Execution results.
    record_count = msg.get("record_count", 0)
    exec_meta = msg.get("exec_meta") or {}
    records = msg.get("records", [])

    if exec_meta:
        collection = exec_meta.get("collection") or exec_meta.get("keyspace") or COLLECTION_NAME
        returned = exec_meta.get("returned", record_count)
        t_ms = exec_meta.get("execution_time_ms", 0)
        st.markdown(
            f"<div class='meta-caption'>Executed against <b>{collection}</b> · "
            f"Returned <b>{returned}</b> record(s) · {t_ms} ms</div>",
            unsafe_allow_html=True,
        )

    if records:
        st.dataframe(records, use_container_width=True, hide_index=True)
    elif msg.get("filter"):
        st.markdown("<div class='result-empty'>No matching records found.</div>", unsafe_allow_html=True)

    status_chips(msg)

    # Debug: raw model response (collapsed).
    if msg.get("raw_response"):
        with st.expander("Raw model response (debug)", expanded=False):
            st.code(msg["raw_response"], language="text")


def render_user_message(msg: Dict[str, Any]) -> None:
    st.markdown(f"<div class='bubble-text'>{msg['content']}</div>", unsafe_allow_html=True)


def render_messages() -> None:
    messages = _current_messages()
    if not messages:
        return
    for idx, msg in enumerate(messages):
        with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🤖"):
            if msg["role"] == "user":
                render_user_message(msg)
            else:
                render_assistant_message(msg, idx)


# ---------------------------------------------------------------------------
# Landing screen.
# ---------------------------------------------------------------------------
def render_landing() -> None:
    st.markdown(
        """
        <div class="welcome">
          <h1>Ask anything about your database</h1>
          <p>Convert natural-language questions into database queries using schema-aware AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="examples-label">Try asking</div>', unsafe_allow_html=True)

    cols = st.columns(3)
    for i, example in enumerate(EXAMPLE_QUERIES):
        with cols[i % 3]:
            if st.button(example, key=f"example_{i}", use_container_width=True):
                st.session_state["pending_question"] = example
                st.rerun()


# ---------------------------------------------------------------------------
# Sidebar (collapsible via Streamlit's native sidebar toggle).
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    current_view = st.session_state.get("_view", "chat")
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="brand-name">{APP_NAME}</div>
              <div class="brand-tag">{APP_TAGLINE}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick return to the conversation from any advanced screen.
        if current_view != "chat":
            if st.button("💬 Back to chat", key="sidebar_back_chat", use_container_width=True):
                st.session_state["_view"] = "chat"
                st.rerun()
            st.divider()

        # New Chat.
        if st.button("+ New chat", key="sidebar_new_chat", use_container_width=True, type="primary"):
            st.session_state["current_conversation_id"] = _new_conversation_id()
            st.session_state["conversations"][st.session_state["current_conversation_id"]] = []
            st.session_state["messages"] = []
            st.session_state["pending_question"] = None
            st.rerun()

        st.markdown("<h3>Recent</h3>", unsafe_allow_html=True)
        convs = st.session_state.get("conversations", {})
        current = st.session_state.get("current_conversation_id")
        # Show most recent conversations first (newest = highest id timestamp).
        ordered = sorted(convs.items(), key=lambda kv: kv[0], reverse=True)
        if not ordered or all(len(m) == 0 for _, m in ordered):
            st.caption("No recent conversations.")
        else:
            for cid, messages in ordered:
                if not messages:
                    continue
                preview = messages[0].get("content", "")[:38]
                label = preview if preview else "(empty chat)"
                active = cid == current
                if st.button(
                    f"{'▪ ' if active else ''}{label}",
                    key=f"conv_{cid}",
                    use_container_width=True,
                    type="primary" if active else "secondary",
                ):
                    st.session_state["current_conversation_id"] = cid
                    st.session_state["messages"] = list(messages)
                    st.rerun()

        st.markdown("<h3>Database</h3>", unsafe_allow_html=True)
        db_options = ["MongoDB", "Cassandra"]
        db = st.selectbox(
            "Backend",
            db_options,
            index=0 if st.session_state.get("selected_db", "MongoDB") == "MongoDB" else 1,
            key="sidebar_db_select",
        )
        st.session_state["selected_db"] = db

        # Database status chips (MongoDB checked live; Cassandra is integration-present).
        mongo_ok, mongo_msg = check_mongodb_status()
        if db == "MongoDB":
            css = "chip-ok" if mongo_ok else "chip-err"
            st.markdown(
                f"<div class='chiprow'><span class='chip {css}'>{'✅' if mongo_ok else '❌'} MongoDB</span></div>",
                unsafe_allow_html=True,
            )
            st.caption(mongo_msg)
        else:
            # Cassandra backend integration exists in code; mark it not operational
            # unless a live cluster + schema are confirmed.
            st.markdown(
                "<div class='chiprow'><span class='chip chip-idle'>⚠️ Cassandra</span></div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Cassandra integration exists in the backend but is not connected to "
                "a live cluster in this environment. Select MongoDB for live queries."
            )
            if st.button("Check Cassandra connection", key="sidebar_check_cassandra", use_container_width=True):
                ok, msg = check_cassandra_status()
                st.success(msg) if ok else st.error(msg)

        st.markdown("<h3>Workspace</h3>", unsafe_allow_html=True)
        if st.button("🗂️ Schema Explorer", key="sidebar_schema", use_container_width=True):
            st.session_state["_view"] = "schema_explorer"
            st.rerun()
        if st.button("📈 Schema Evolution", key="sidebar_evolution", use_container_width=True):
            st.session_state["_view"] = "schema_evolution"
            st.rerun()
        if st.button("📊 Evaluation Metrics", key="sidebar_eval", use_container_width=True):
            st.session_state["_view"] = "evaluation"
            st.rerun()
        if st.button("⚙️ Settings / About", key="sidebar_settings", use_container_width=True):
            st.session_state["_view"] = "settings"
            st.rerun()

        st.divider()
        st.markdown("<h3>Status</h3>", unsafe_allow_html=True)
        ollama_ok, ollama_msg = check_ollama_status()
        st.markdown(
            f"<div class='chiprow'>"
            f"<span class='chip {'chip-ok' if ollama_ok else 'chip-err'}'>{'✅' if ollama_ok else '❌'} Ollama</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.caption(ollama_msg)
        st.caption(f"Model: {llm_client.MODEL_NAME}")
        st.caption(
            "Smaller models (qwen2.5:0.5b) can hallucinate fields; use a larger "
            "local model via OLLAMA_MODEL for more reliable generation."
        )

    return st.session_state.get("_view", "chat")


# ---------------------------------------------------------------------------
# Advanced screens (Schema Explorer / Schema Evolution / Evaluation / Settings).
# ---------------------------------------------------------------------------
def list_snapshots() -> List[Dict[str, Any]]:
    snapshots: List[Dict[str, Any]] = []
    if not os.path.isdir(SCHEMA_DIR):
        return snapshots
    for name in os.listdir(SCHEMA_DIR):
        if name.startswith("students_v") and name.endswith(".json"):
            try:
                version = int(name.split("_v")[1].split(".")[0])
            except (ValueError, IndexError):
                continue
            snapshots.append({"version": version, "file": name})
    snapshots.sort(key=lambda item: item["version"])
    return snapshots


def check_schema_changes() -> Dict[str, Any]:
    """Reuse the existing schema monitor/comparator/extractor modules."""
    latest_path, latest_version = get_latest_snapshot()
    if latest_path is None:
        current_schema = extract_collection_schema(COLLECTION_NAME)
        save_schema_version(current_schema, "v1")
        return {
            "latest_version": "v1",
            "changes": None,
            "has_changes": False,
            "created": "v1",
            "message": "No previous snapshot. Created students_v1.json.",
        }
    old_schema = load_schema(str(latest_path))
    current_schema = extract_collection_schema(COLLECTION_NAME)
    changes = compare_schemas(old_schema, current_schema.model_dump())
    has_changes = any([
        changes["added_fields"],
        changes["removed_fields"],
        changes["changed_types"],
    ])
    result: Dict[str, Any] = {
        "latest_version": f"v{latest_version}",
        "changes": changes,
        "has_changes": has_changes,
    }
    if not has_changes:
        result["message"] = "No schema changes detected."
        return result
    next_version = latest_version + 1
    save_schema_version(current_schema, f"v{next_version}")
    result["new_version"] = f"v{next_version}"
    result["has_changes"] = True
    result["message"] = (
        f"Schema changes detected. Created students_v{next_version}.json."
    )
    return result


def render_schema_explorer() -> None:
    st.title("🗂️ Schema Explorer")
    st.caption("Inspect the current extracted schema for the students collection.")

    mongo_ok, mongo_msg = check_mongodb_status()
    if not mongo_ok:
        st.error("❌ " + mongo_msg)
        return

    if st.button("Refresh Schema", key="explore_refresh", type="primary"):
        with st.spinner("Extracting schema and re-indexing into ChromaDB..."):
            try:
                index_schema()
                st.success("Schema re-indexed into ChromaDB.")
            except Exception as exc:
                st.error(f"Schema refresh failed: {exc}")

    st.divider()

    try:
        schema = load_latest_schema()
    except FileNotFoundError:
        st.warning("No schema snapshot found. Click 'Refresh Schema' first.")
        return

    col_v, col_coll = st.columns(2)
    with col_v:
        files = list_snapshots()
        latest = files[-1]["version"] if files else "?"
        st.metric("Latest schema version", f"v{latest}")
    with col_coll:
        st.metric("Collection", schema.get("collection", COLLECTION_NAME))

    st.subheader("Field paths, types, and sample values")
    rows = []
    for field in schema.get("fields", []):
        samples = field.get("sample_values") or []
        rows.append({
            "field_path": field["path"],
            "types": ", ".join(field.get("types", [])),
            "sample_values": ", ".join(str(s) for s in samples[:5]),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_schema_evolution() -> None:
    st.title("📈 Schema Evolution")
    st.caption(
        "Compare the live database schema against the latest saved snapshot. "
        "A new snapshot is created only when a real change is detected."
    )

    mongo_ok, mongo_msg = check_mongodb_status()
    if not mongo_ok:
        st.error("❌ " + mongo_msg)
        return

    st.subheader("Available schema snapshots")
    snapshots = list_snapshots()
    if snapshots:
        st.dataframe(snapshots, use_container_width=True, hide_index=True)
    else:
        st.info("No schema snapshots found.")

    st.divider()

    if st.button("Check for Changes", key="evolve_check", type="primary"):
        with st.spinner("Comparing live schema to latest snapshot..."):
            try:
                outcome = check_schema_changes()
                st.session_state["schema_outcome"] = outcome
            except Exception as exc:
                st.error(f"Schema change check failed: {exc}")

    outcome = st.session_state.get("schema_outcome")
    if outcome:
        st.subheader("Change detection result")
        if outcome.get("created"):
            st.info(outcome["message"])
        elif outcome.get("has_changes"):
            st.success(outcome["message"])
            changes = outcome["changes"]
            c1, c2, c3 = st.columns(3)
            with c1:
                st.write("**Added fields**")
                st.write(changes["added_fields"] or "—")
            with c2:
                st.write("**Removed fields**")
                st.write(changes["removed_fields"] or "—")
            with c3:
                st.write("**Changed types**")
                st.write(changes["changed_types"] or "—")
            st.write("New snapshot:", outcome.get("new_version"))
        else:
            st.info(outcome.get("message", "No schema changes detected."))


def render_evaluation() -> None:
    st.title("📊 Evaluation Metrics")
    st.caption(
        "Measured against the real MongoDB collection and the local Ollama model. "
        "Values are produced by running the actual evaluation modules — nothing is invented."
    )

    ollama_ok, ollama_msg = check_ollama_status()
    mongo_ok, mongo_msg = check_mongodb_status()
    if not ollama_ok:
        st.error("❌ " + ollama_msg)
    if not mongo_ok:
        st.error("❌ " + mongo_msg)
    if not (ollama_ok and mongo_ok):
        return

    st.subheader("Schema retrieval — Recall@5 (English)")
    st.caption("Six manually labeled queries checked against the top-5 fields retrieved from ChromaDB.")
    if st.button("Run retrieval evaluation", key="eval_recall", type="primary"):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evaluate_recall_at_k(RETRIEVAL_TEST_CASES, k=5)
        st.text(buf.getvalue())

    st.divider()

    st.subheader("Query generation — exact-match & execution (English sample)")
    st.caption(
        "Runs a fixed set of questions through the generator and checks whether the "
        "produced filter matches the expected filter and executes against MongoDB."
    )
    if st.button("Run query-generation evaluation", key="eval_gen", type="primary"):
        with st.spinner("Running query-generation evaluation..."):
            report = evaluate_query_generation(QUERY_GEN_TEST_CASES)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Exact-match accuracy", f"{report['exact_hits']}/{report['total']} ({report['exact_match_accuracy']:.0%})")
        with c2:
            st.metric("Execution accuracy", f"{report['exec_hits']}/{report['total']} ({report['execution_accuracy']:.0%})")
        with c3:
            st.metric("LLM accuracy score", f"{report['llm_accuracy_score']:.0%}")
        st.caption(
            "LLM accuracy score = mean of exact-match and execution accuracy. "
            "Small sample set — directional only, not a general accuracy claim."
        )
        display_rows = [
            {
                "question": row["question"],
                "expected": json.dumps(row["expected"]),
                "actual": json.dumps(row["actual"]) if row["actual"] else None,
                "exact_match": "✅" if row["exact_match"] else "❌",
                "executed": "✅" if row["executed"] else "❌",
                "records": row["records"],
                "error": row["error"] or "",
            }
            for row in report["rows"]
        ]
        st.dataframe(display_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Language coverage")
    st.markdown(
        "| Language | Support | Notes |\n"
        "|----------|---------|-------|\n"
        "| English | Native pipeline | Full RAG → Ollama → validation → execution. |\n"
        "| Marathi (Devanagari) | Keyword preprocessor → English | Covers six mapped demo phrases only. |\n"
        "| Hindi / code-mixed | Not implemented | Flagged as future work (multilingual embeddings + larger model). |",
        unsafe_allow_html=True,
    )


def render_settings() -> None:
    st.title("⚙️ Settings / About")
    st.markdown(
        f"""
        ### {APP_NAME}
        Schema-adaptive multilingual natural-language to NoSQL query generation using RAG.

        **Pipeline**
        Natural-language input → language processing (Marathi preprocessor) →
        schema-aware retrieval (ChromaDB RAG) → prompt construction → local LLM (Ollama)
        → query parsing → schema validation → database execution → conversational response.

        **Backends**
        - MongoDB (default): `collegeDB.students` — fully operational.
        - Cassandra: integration modules exist in `backend/query/cassandra_*` but are not
          connected to a live cluster in this environment, so Cassandra is not offered as
          an operational backend until a cluster is available and validated.

        **Data safety**
        - Only read-only queries are ever executed (validated filters / SELECT-only CQL).
        - No credentials or environment variables are exposed in the UI.

        **Tech stack**
        Streamlit · Python · pymongo · Ollama · ChromaDB · Sentence Transformers.
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.subheader("Connection status (live)")
    mongo_ok, mongo_msg = check_mongodb_status()
    ollama_ok, ollama_msg = check_ollama_status()
    st.write("MongoDB:", "✅" if mongo_ok else "❌", mongo_msg)
    st.write("Ollama:", "✅" if ollama_ok else "❌", ollama_msg)
    st.write("Selected backend:", st.session_state.get("selected_db", "MongoDB"))


# ---------------------------------------------------------------------------
# App entry point.
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} · NL-to-NoSQL",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    # ------------------------------------------------------------------
    # Process a queued question (e.g. from an example card clicked on the
    # previous run) before rendering, so the sidebar "Recent" list and the
    # assistant reply are both up to date.
    # ------------------------------------------------------------------
    pending = st.session_state.pop("pending_question", None)
    if pending:
        _handle_user_message(pending)

    view = render_sidebar()

    # ------------------------------------------------------------------
    # Main chat area.
    # ------------------------------------------------------------------
    if view == "chat":
        messages = _current_messages()
        if not messages:
            render_landing()

        render_messages()

        # Chat input at the bottom: multiline, Enter to submit,
        # Shift + Enter for a new line.
        user_input = st.chat_input("Ask anything about your database")
        if user_input:
            _handle_user_message(user_input)
            st.rerun()
    elif view == "schema_explorer":
        render_schema_explorer()
    elif view == "schema_evolution":
        render_schema_evolution()
    elif view == "evaluation":
        render_evaluation()
    elif view == "settings":
        render_settings()


def _handle_user_message(question: str) -> None:
    """Append a user message, run the pipeline, and append the assistant reply."""
    messages = _current_messages()
    messages.append(_new_user_message(question))
    with st.spinner("Assistant is thinking…"):
        result = run_pipeline(question, st.session_state.get("selected_db", "MongoDB"))
    messages.append(_new_assistant_message(question, result))
    _set_current_messages(messages)


if __name__ == "__main__":
    main()
