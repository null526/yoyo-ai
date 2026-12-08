import os
import re
import secrets
import sqlite3
import threading
import urllib.parse
from functools import wraps

import requests
from flask import Flask, request, jsonify, render_template, session, g
from werkzeug.security import generate_password_hash, check_password_hash
from openai import OpenAI

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

DB_PATH = os.environ.get("YOYOAI_DB_PATH") or "/tmp/yoyoai.db"
DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()
USE_PG = DATABASE_URL.startswith("postgres://") or DATABASE_URL.startswith("postgresql://")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED = False

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

FOUNDER_EMAIL = "fondator@yoyoai.com"
FOUNDER_PASSWORD = os.environ.get("FOUNDER_PASSWORD") or "radutandrei14yanys"
FOUNDER_NAME = "Radut Yanys Andrei"

DEFAULT_SYSTEM_PROMPT = """
Ești yoyoAI, un asistent conversațional prietenos, clar, detaliat și util.
Răspunzi în limba în care scrie utilizatorul (de obicei în limba română).
Scrie natural, cursiv și complet, fără să tai răspunsul brusc.
Folosește paragrafe clare și numerotare simplă când este nevoie.
Când primești rezultate din căutări web, Wikipedia sau YouTube, folosește-le și menționează sursele sau linkurile relevante.
"""

TEXT_MODEL = os.environ.get("GROQ_TEXT_MODEL") or "openai/gpt-oss-120b"
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct"


class DBWrapper:
    def __init__(self, conn, is_pg: bool):
        self.conn = conn
        self.is_pg = is_pg

    def _sql(self, query: str) -> str:
        if self.is_pg:
            return query.replace("?", "%s")
        return query

    def execute(self, query: str, params=()):
        cur = self.conn.cursor()
        cur.execute(self._sql(query), params)
        return cur

    def executescript(self, script: str):
        if self.is_pg:
            cur = self.conn.cursor()
            for stmt in [s.strip() for s in script.split(";") if s.strip()]:
                cur.execute(stmt)
            return cur
        return self.conn.executescript(script)

    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.close()


def _row_to_dict(cursor, row):
    if row is None:
        return None
    if isinstance(row, sqlite3.Row):
        return dict(row)
    cols = [d[0] for d in cursor.description]
    return dict(zip(cols, row))


def _rows_to_dicts(cursor, rows):
    if not rows:
        return []
    if isinstance(rows[0], sqlite3.Row):
        return [dict(r) for r in rows]
    cols = [d[0] for d in cursor.description]
    return [dict(zip(cols, r)) for r in rows]


def _connect_db():
    if USE_PG:
        import psycopg2
        conn = psycopg2.connect(DATABASE_URL)
        return DBWrapper(conn, True)

    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return DBWrapper(conn, False)


def seed_founder_and_settings(db: DBWrapper):
    row = db.execute("SELECT id FROM users WHERE email = ?", (FOUNDER_EMAIL,)).fetchone()
    if not row:
        pw_hash = generate_password_hash(FOUNDER_PASSWORD)
        if USE_PG:
            cur = db.execute(
                "INSERT INTO users (email, name, password_hash, is_founder) VALUES (?, ?, ?, TRUE) RETURNING id",
                (FOUNDER_EMAIL, FOUNDER_NAME, pw_hash),
            )
            founder_id = cur.fetchone()[0]
        else:
            cur = db.execute(
                "INSERT INTO users (email, name, password_hash, is_founder) VALUES (?, ?, ?, 1)",
                (FOUNDER_EMAIL, FOUNDER_NAME, pw_hash),
            )
            founder_id = cur.lastrowid

        db.execute(
            "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
            (founder_id, "Conversație fondator"),
        )

    defaults = {
        "welcome_msg": "Salut! Sunt yoyoAI. Cu ce te pot ajuta azi?",
        "system_prompt": DEFAULT_SYSTEM_PROMPT.strip(),
        "announcement": "",
    }
    for k, v in defaults.items():
        existing = db.execute("SELECT setting_key FROM app_settings WHERE setting_key = ?", (k,)).
