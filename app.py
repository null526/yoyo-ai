import base64
import os
import re
import secrets
import sqlite3
import threading
import urllib.parse
from functools import wraps

import requests
from flask import Flask, g, jsonify, render_template, request, session
from openai import OpenAI
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

DB_PATH = os.environ.get("YOYOAI_DB_PATH") or "/tmp/yoyoai.db"
RAW_DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip().replace("postgres://", "postgresql://", 1)
_DB_INIT_LOCK, _DB_INITIALIZED, _FORCE_SQLITE = threading.Lock(), False, False

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")

FOUNDER_EMAIL = "fondator@yoyoai.com"
FOUNDER_PASSWORD = os.environ.get("FOUNDER_PASSWORD") or "radutandrei14yanys"
FOUNDER_NAME = "Radut Yanys Andrei"
DEFAULT_WELCOME = "Salut! Sunt yoyoAI. Cu ce te pot ajuta azi?"
DEFAULT_SYSTEM_PROMPT = (
    "Esti yoyoAI, un asistent conversational prietenos, clar si util. "
    "Raspunzi in limba in care scrie utilizatorul (de obicei romana), natural si complet."
)
TEXT_MODEL = os.environ.get("GROQ_TEXT_MODEL") or "openai/gpt-oss-120b"
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct"


def using_pg():
    return not _FORCE_SQLITE and RAW_DATABASE_URL.startswith("postgresql://")


class DBWrapper:
    def __init__(self, conn, is_pg):
        self.conn = conn
        self.is_pg = is_pg

    def execute(self, query, params=()):
        cur = self.conn.cursor()
        cur.execute(query.replace("?", "%s") if self.is_pg else query, params)
        return cur

    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.close()


def _row_to_dict(cur, row):
    if row is None:
        return None
    if isinstance(row, sqlite3.Row):
        return dict(row)
    return dict(zip([d[0] for d in cur.description], row))


def _rows_to_dicts(cur, rows):
    if not rows:
        return []
    if isinstance(rows[0], sqlite3.Row):
        return [dict(r) for r in rows]
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in rows]


def _connect_sqlite():
    d = os.path.dirname(DB_PATH)
    if d:
        os.makedirs(d, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return DBWrapper(conn, False)


def _connect_db():
    global _FORCE_SQLITE
    if using_pg():
        try:
            import psycopg2

            return DBWrapper(psycopg2.connect(RAW_DATABASE_URL, connect_timeout=10), True)
        except Exception:
            _FORCE_SQLITE = True
    return _connect_sqlite()


def _apply_schema(db):
    pk = "SERIAL PRIMARY KEY" if db.is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    fk = "" if db.is_pg else ", FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE"
    fk_m = (
        ""
        if db.is_pg
        else ", FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE, FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE"
    )
    fb = "BOOLEAN NOT NULL DEFAULT FALSE" if db.is_pg else "INTEGER NOT NULL DEFAULT 0"
    stmts = [
        f"CREATE TABLE IF NOT EXISTS users (id {pk}, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL, password_hash TEXT NOT NULL, is_founder {fb}, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)",
        f"CREATE TABLE IF NOT EXISTS conversations (id {pk}, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, title TEXT NOT NULL DEFAULT 'Conversatie noua', updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP{fk})",
        f"CREATE TABLE IF NOT EXISTS messages (id {pk}, conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, role TEXT NOT NULL, content TEXT NOT NULL, attachment_name TEXT DEFAULT '', image_data TEXT DEFAULT '', created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP{fk_m})",
        "CREATE TABLE IF NOT EXISTS app_settings (setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL)",
        f"CREATE TABLE IF NOT EXISTS global_chat (id {pk}, author TEXT NOT NULL, content TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)",
        f"CREATE TABLE IF NOT EXISTS admin_v2_items (id {pk}, title TEXT NOT NULL, body TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)",
    ]
    for s in stmts:
        db.execute(s)
    db.commit()


def _insert_id(db, query, params):
    if db.
