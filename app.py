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
RAW_DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()
if RAW_DATABASE_URL.startswith("postgres://"):
    RAW_DATABASE_URL = RAW_DATABASE_URL.replace("postgres://", "postgresql://", 1)

_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED = False
_FORCE_SQLITE = False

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


def using_pg() -> bool:
    return not _FORCE_SQLITE and RAW_DATABASE_URL.startswith("postgresql://")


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


def _connect_sqlite():
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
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
            conn = psycopg2.connect(RAW_DATABASE_URL, connect_timeout=10)
            return DBWrapper(conn, True)
        except Exception:
            _FORCE_SQLITE = True
    return _connect_sqlite()


def seed_founder_and_settings(db: DBWrapper):
    row = db.execute("SELECT id FROM users WHERE email = ?", (FOUNDER_EMAIL,)).fetchone()
    if not row:
        pw_hash = generate_password_hash(FOUNDER_PASSWORD)
        if db.is_pg:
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
        existing = db.execute("SELECT setting_key FROM app_settings WHERE setting_key = ?", (k,)).fetchone()
        if not existing:
            db.execute(
                "INSERT INTO app_settings (setting_key, setting_value) VALUES (?, ?)",
                (k, v),
            )
    db.commit()


def init_db():
    global _DB_INITIALIZED, _FORCE_SQLITE
    if _DB_INITIALIZED:
        return
    with _DB_INIT_LOCK:
        if _DB_INITIALIZED:
            return
        db = _connect_db()
        try:
            if db.is_pg:
                db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        email TEXT NOT NULL UNIQUE,
                        name TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        is_founder BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS conversations (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        title TEXT NOT NULL DEFAULT 'Conversație nouă',
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id SERIAL PRIMARY KEY,
                        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        attachment_name TEXT DEFAULT '',
                        image_data TEXT DEFAULT '',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS app_settings (
                        setting_key TEXT PRIMARY KEY,
                        setting_value TEXT NOT NULL
                    );
                    """
                )
            else:
                db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        email TEXT NOT NULL UNIQUE,
                        name TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        is_founder INTEGER NOT NULL DEFAULT 0,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS conversations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        title TEXT NOT NULL DEFAULT 'Conversație nouă',
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id INTEGER NOT NULL,
                        user_id INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        attachment_name TEXT DEFAULT '',
                        image_data TEXT DEFAULT '',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE,
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS app_settings (
                        setting_key TEXT PRIMARY KEY,
                        setting_value TEXT NOT NULL
                    );
                    """
                )
            seed_founder_and_settings(db)
            _DB_INITIALIZED = True
        except Exception:
            try:
                db.close()
            except Exception:
                pass
            _FORCE_SQLITE = True
            db = _connect_sqlite()
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    is_founder INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL DEFAULT 'Conversație nouă',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    attachment_name TEXT DEFAULT '',
                    image_data TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    setting_key TEXT PRIMARY KEY,
                    setting_value TEXT NOT NULL
                );
                """
            )
            seed_founder_and_settings(db)
            _DB_INITIALIZED = True
        finally:
            try:
                db.close()
            except Exception:
                pass


def get_db():
    init_db()
    if "db" not in g:
        g.db = _connect_db()
    return g.db


@app.teardown_appcontext
def close_db(error):
    db = g.pop("db", None)
    if db is not None:
        try:
            db.close()
        except Exception:
            pass


def get_settings_map():
    db = get_db()
    cur = db.execute("SELECT setting_key, setting_value FROM app_settings")
    rows = cur.fetchall()
    out = {
        "welcome_msg": "Salut! Sunt yoyoAI. Cu ce te pot ajuta azi?",
        "system_prompt": DEFAULT_SYSTEM_PROMPT.strip(),
        "announcement": "",
    }
    for r in rows:
        out[r[0]] = r[1]
    return out


def normalize_email(raw_email: str) -> str:
    cleaned = (raw_email or "").strip().lower()
    if not cleaned:
        return ""
    if "@" not in cleaned:
        cleaned = f"{cleaned}@yoyoai.com"
    return cleaned


def make_title_from_text(text: str) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return "Conversație nouă"
    if len(clean) <= 38:
        return clean
    return clean[:38].rstrip() + "..."


def get_current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    db = get_db()
    cur = db.execute(
        "SELECT id, email, name, is_founder FROM users WHERE id = ?",
        (user_id,),
    )
    row = _row_to_dict(cur, cur.fetchone())
    if not row:
        session.clear()
        return None
    is_founder = bool(row.get("is_founder")) or (row["email"].lower() == FOUNDER_EMAIL)
    return {
        "id": row["id"],
        "email": row["email"],
        "name": row["name"],
        "is_founder": is_founder,
    }


def login_required_api(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = get_current_user()
        if not user:
            return jsonify({"error": "Autentificare necesară.", "auth_required": True}), 401
        g.current_user = user
        return fn(*args, **kwargs)
    return wrapper


def founder_required_api(fn):
    @wraps(fn)
    @login_required_api
    def wrapper(*args, **kwargs):
        if not g.current_user.get("is_founder"):
            return jsonify({"error": "Acces interzis. Doar fondatorul are acces."}), 403
        return fn(*args, **kwargs)
    return wrapper


def ensure_user_conversation(user_id: int, conv_id=None):
    db = get_db()
    if conv_id is not None:
        try:
            cid = int(conv_id)
            cur = db.execute(
                "SELECT id, title, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                (cid, user_id),
            )
            row = _row_to_dict(cur, cur.fetchone())
            if row:
                return row
        except (TypeError, ValueError):
            pass

    cur = db.execute(
        "SELECT id, title, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
        (user_id,),
    )
    latest = _row_to_dict(cur, cur.fetchone())
    if latest:
        return latest

    if db.is_pg:
        ins = db.execute(
            "INSERT INTO conversations (user_id, title) VALUES (?, ?) RETURNING id",
            (user_id, "Conversație nouă"),
        )
        new_id = ins.fetchone()[0]
    else:
        ins = db.execute(
            "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
            (user_id, "Conversație nouă"),
        )
        new_id = ins.lastrowid
    db.commit()

    cur2 = db.execute("SELECT id, title, updated_at FROM conversations WHERE id = ?", (new_id,))
    return _row_to_dict(cur2, cur2.fetchone())


def get_conversation_messages(user_id: int, conv_id: int):
    db = get_db()
    cur = db.execute(
        "SELECT id, role, content, attachment_name, image_data, created_at FROM messages WHERE conversation_id = ? AND user_id = ? ORDER BY id ASC",
        (conv_id, user_id),
    )
    rows = _rows_to_dicts(cur, cur.fetchall())
    return [
        {
            "id": r["id"],
            "role": r["role"],
            "content": r["content"],
            "attachment_name": r.get("attachment_name") or "",
            "image_data": r.get("image_data") or "",
        }
        for r in rows
    ]


def search_wikipedia(query: str) -> str:
    clean_q = re.sub(r"\b(cauta|căută|pe wikipedia|wikipedia|despre|cine este|ce este)\b", "", query, flags=re.I).strip() or query
    for lang in ("ro", "en"):
        try:
            url = f"https://{lang}.wikipedia.org/w/api.php"
            params = {
                "action": "query",
                "list": "search",
                "srsearch": clean_q,
                "format": "json",
                "srlimit": 3,
            }
            resp = requests.get(url, params=params, timeout=6, headers={"User-Agent": "yoyoAI/1.0"})
            if resp.ok:
                items = resp.json().get("query", {}).get("search", [])
                if items:
                    lines = []
                    for it in items:
                        title = it.get("title", "")
                        snippet = re.sub(r"<[^>]+>", "", it.get("snippet", ""))
                        page_url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                        lines.append(f"[Wikipedia {lang.upper()}] {title}: {snippet} ({page_url})")
                    return "\n".join(lines)
        except Exception:
            continue
    return ""


def search_web_and_youtube(query: str) -> str:
    parts = []
    q_lower = query.lower()
    if "youtube" in q_lower or "video" in q_lower or "muzica" in q_lower or "muzică" in q_lower:
        yt_q = urllib.parse.quote(query)
        parts.append(f"[YouTube] Căutare directă: https://www.youtube.com/results?search_query={yt_q}")

    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=6,
            headers={"User-Agent": "yoyoAI/1.0"},
        )
        if resp.ok:
            data = resp.json()
            if data.get("AbstractText"):
                parts.append(f"[Web] {data.get('Heading', '')}: {data['AbstractText']} ({data.get('AbstractURL', '')})")
            for rel in (data.get("RelatedTopics") or [])[:4]:
                if isinstance(rel, dict) and rel.get("Text"):
                    parts.append(f"[Web] {rel['Text']} ({rel.get('FirstURL', '')})")
    except Exception:
        pass

    wiki = search_wikipedia(query)
    if wiki:
        parts.append(wiki)

    return "\n".join(parts).strip()


def wants_search(text: str) -> bool:
    t = text.lower()
    triggers = ["cauta", "căută", "pe net", "pe internet", "google", "youtube", "wikipedia", "știri", "stiri", "vremea", "pret", "preț", "cine e", "cine este", "cand s-a", "când s-a"]
    return any(w in t for w in triggers)


def wants_image_generation(text: str) -> bool:
    t = text.lower()
    triggers = ["genereaza o imagine", "generează o imagine", "creaza o imagine", "creează o imagine", "deseneaza", "desenează", "fa o poza", "fă o poză", "generate image", "draw "]
    return any(w in t for w in triggers)


def generate_image_data_uri(prompt: str) -> str:
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or "").strip()
    if hf_token:
        try:
            r = requests.post(
                "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell",
                headers={"Authorization": f"Bearer {hf_token}"},
                json={"inputs": prompt},
                timeout=35,
            )
            if r.ok and r.headers.get("content-type", "").startswith("image/"):
                import base64
                b64 = base64.b64encode(r.content).decode("utf-8")
                return f"data:{r.headers['content-type']};base64,{b64}"
        except Exception:
            pass

    safe_label = re.sub(r"[<>&\"']", "", (prompt or "yoyoAI")[:46])
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">
      <defs>
        <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#0f172a"/>
          <stop offset="50%" stop-color="#132a4a"/>
          <stop offset="100%" stop-color="#0f766e"/>
        </linearGradient>
      </defs>
      <rect width="640" height="360" rx="20" fill="url(#bg)"/>
      <circle cx="320" cy="145" r="56" fill="#111827" stroke="#2dd4bf" stroke-width="4"/>
      <circle cx="320" cy="145" r="24" fill="#1e293b" stroke="#38bdf8" stroke-width="3"/>
      <circle cx="320" cy="145" r="8" fill="#5eead4"/>
      <text x="320" y="238" text-anchor="middle" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="20" font-weight="600">yoyoAI Studio</text>
      <text x="320" y="272" text-anchor="middle" fill="#99f6e4" font-family="system-ui, sans-serif" font-size="14">{safe_label}</text>
    </svg>"""
    import base64
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("utf-8")


@app.get("/")
def index():
    init_db()
    try:
        settings = get_settings_map()
    except Exception:
        settings = {
            "welcome_msg": "Salut! Sunt yoyoAI. Cu ce te pot ajuta azi?",
            "announcement": "",
        }
    return render_template(
        "index.html",
        welcome_msg=settings.get("welcome_msg", "Salut! Sunt yoyoAI. Cu ce te pot ajuta azi?"),
        announcement=settings.get("announcement", ""),
    )


@app.post("/api/auth/register")
def api_register():
    try:
        data = request.get_json(silent=True) or {}
        email = normalize_email(data.get("email") or "")
        name = (data.get("name") or "").strip()
        password = data.get("password") or ""

        if not email or len(email) < 5 or "@" not in email or "." not in email.split("@")[-1]:
            return jsonify({"error": "Introdu o adresă validă de tip nume@yoyoai.com."}), 400

        if len(password) < 4:
            return jsonify({"error": "Parola trebuie să aibă cel puțin 4 caractere."}), 400

        if not name:
            name = email.split("@")[0].replace(".", " ").replace("_", " ").title()

        db = get_db()
        existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            return jsonify({"error": "Există deja un cont cu această adresă. Apasă pe Autentificare."}), 409

        is_founder = email == FOUNDER_EMAIL
        pw_hash = generate_password_hash(password)

        if db.is_pg:
            cur = db.execute(
                "INSERT INTO users (email, name, password_hash, is_founder) VALUES (?, ?, ?, ?) RETURNING id",
                (email, name, pw_hash, is_founder),
            )
            user_id = cur.fetchone()[0]
            conv_cur = db.execute(
                "INSERT INTO conversations (user_id, title) VALUES (?, ?) RETURNING id",
                (user_id, "Conversație nouă"),
            )
            conv_id = conv_cur.fetchone()[0]
        else:
            cur = db.execute(
                "INSERT INTO users (email, name, password_hash, is_founder) VALUES (?, ?, ?, ?)",
                (email, name, pw_hash, 1 if is_founder else 0),
            )
            user_id = cur.lastrowid
            conv_cur = db.execute(
                "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
                (user_id, "Conversație nouă"),
            )
            conv_id = conv_cur.lastrowid

        db.commit()
        session.clear()
        session["user_id"] = user_id

        return jsonify({
            "ok": True,
            "user": {"id": user_id, "email": email, "name": name, "is_founder": is_founder},
            "active_conversation_id": conv_id,
        })
    except Exception as exc:
        return jsonify({"error": f"Eroare la creare cont: {exc}"}), 500


@app.post("/api/auth/login")
def api_login():
    try:
        data = request.get_json(silent=True) or {}
        email = normalize_email(data.get("email") or "")
        password = data.get("password") or ""

        if not email or not password:
            return jsonify({"error": "Completează adresa (ex: nume@yoyoai.com) și parola."}), 400

        db = get_db()
        cur = db.execute(
            "SELECT id, email, name, password_hash, is_founder FROM users WHERE email = ?",
            (email,),
        )
        row = _row_to_dict(cur, cur.fetchone())

        if not row or not check_password_hash(row["password_hash"], password):
            return jsonify({"error": "Adresă sau parolă incorectă."}), 401

        is_founder = bool(row.get("is_founder")) or
