"""SQLite-хранилище тикетов и документов базы знаний PayFlow."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "payflow.db"

DEPT_MAP = {
    "техподдержка": "Техподдержка",
    "работа_с_клиентами": "Работа с клиентами",
    "продажи": "Продажи",
    "задолженность": "Задолженность",
    "аналитика": "Аналитика",
}
DOC_TYPES = {"faq", "reglament", "script", "guide"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    department TEXT NOT NULL,
    task_type TEXT,
    text TEXT,
    client_message TEXT NOT NULL,
    thread TEXT NOT NULL,
    labels TEXT NOT NULL,
    metadata TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id TEXT PRIMARY KEY,
    department TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    title TEXT,
    content TEXT NOT NULL,
    source_file TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tickets_department ON tickets(department);
CREATE INDEX IF NOT EXISTS idx_kb_department ON kb_documents(department);
CREATE INDEX IF NOT EXISTS idx_kb_doc_type ON kb_documents(doc_type);
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def parse_markdown_doc(path: Path) -> dict:
    content = path.read_text(encoding="utf-8")
    title = None

    match = re.search(r"---\s*\n(.*?)\n\s*---", content, re.DOTALL)
    if match:
        for line in match.group(1).split("\n"):
            if line.strip().lower().startswith("title:"):
                title = line.split(":", 1)[1].strip().strip("\"'")
                break
        body = content.split("---", 2)[-1].strip()
    else:
        body = content.strip()

    parts = path.stem.split("_")
    type_idx = next((i for i, p in enumerate(parts) if p.lower() in DOC_TYPES), -1)
    if type_idx > 0:
        dept_key = "_".join(parts[:type_idx]).lower()
        doc_type = parts[type_idx].lower()
        department = DEPT_MAP.get(dept_key, dept_key.replace("_", " ").title())
    else:
        department = "Unknown"
        doc_type = "guide"

    return {
        "doc_id": path.stem,
        "department": department,
        "doc_type": doc_type,
        "title": title,
        "content": body,
        "source_file": path.name,
    }


def _client_message(ticket: dict) -> str:
    thread = ticket.get("thread") or []
    if thread and isinstance(thread[0], dict):
        msg = thread[0].get("text") or thread[0].get("content") or ""
        if msg:
            return msg
    return ticket.get("text", "")


def import_tickets_from_json(tickets_dir: Path, db_path: Path | None = None) -> int:
    init_db(db_path)
    count = 0

    with connect(db_path) as conn:
        conn.execute("DELETE FROM tickets")
        for file in sorted(tickets_dir.glob("*.json")):
            items = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(items, list):
                items = [items]
            for ticket in items:
                labels = ticket.get("labels") or {}
                department = labels.get("department", "")
                client_message = _client_message(ticket)
                if not department or not client_message:
                    continue
                conn.execute(
                    """
                    INSERT INTO tickets
                    (ticket_id, department, task_type, text, client_message, thread, labels, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket["ticket_id"],
                        department,
                        labels.get("task_type"),
                        ticket.get("text", ""),
                        client_message,
                        json.dumps(ticket.get("thread") or [], ensure_ascii=False),
                        json.dumps(labels, ensure_ascii=False),
                        json.dumps(ticket.get("metadata") or {}, ensure_ascii=False),
                    ),
                )
                count += 1
        conn.commit()

    return count


def import_documents_from_md(docs_dir: Path, db_path: Path | None = None) -> int:
    init_db(db_path)
    count = 0

    with connect(db_path) as conn:
        conn.execute("DELETE FROM kb_documents")
        for file in sorted(docs_dir.glob("*.md")):
            doc = parse_markdown_doc(file)
            conn.execute(
                """
                INSERT OR REPLACE INTO kb_documents
                (doc_id, department, doc_type, title, content, source_file)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["doc_id"],
                    doc["department"],
                    doc["doc_type"],
                    doc["title"],
                    doc["content"],
                    doc["source_file"],
                ),
            )
            count += 1
        conn.commit()

    return count


def load_classification_samples(*, augment: bool = False, db_path: Path | None = None) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT client_message, department FROM tickets ORDER BY id"
        ).fetchall()

    samples: list[dict] = []
    for row in rows:
        text = row["client_message"]
        label = row["department"]
        if not text or not label:
            continue
        if augment:
            samples.extend(
                [
                    {"text": text, "label": label},
                    {"text": text + "?", "label": label},
                    {"text": "Помогите: " + text, "label": label},
                    {"text": text.replace("о", "а"), "label": label},
                ]
            )
        else:
            samples.append({"text": text, "label": label})

    return samples


def load_kb_documents(db_path: Path | None = None) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT doc_id, department, doc_type, title, content, source_file
            FROM kb_documents
            ORDER BY doc_id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def stats(db_path: Path | None = None) -> dict:
    with connect(db_path) as conn:
        tickets = conn.execute("SELECT COUNT(*) AS c FROM tickets").fetchone()["c"]
        docs = conn.execute("SELECT COUNT(*) AS c FROM kb_documents").fetchone()["c"]
        departments = conn.execute(
            "SELECT department, COUNT(*) AS c FROM tickets GROUP BY department ORDER BY department"
        ).fetchall()
    return {
        "tickets": tickets,
        "documents": docs,
        "departments": {row["department"]: row["c"] for row in departments},
    }
