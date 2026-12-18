import base64
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
import urllib.parse
from functools import wraps

import requests
from flask import Flask, abort, g, jsonify, render_template, request, send_from_directory, session
from openai import OpenAI
from werkzeug.security import check_password_hash, generate_password_hash

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("yoyoai")

app = Flask(__name__)

_secret = os.environ.get("SECRET_KEY")
if not _secret:
    log.warning("SECRET_KEY nu este setat: utilizatorii vor fi deconectati la fiecare repornire.")
    _secret = secrets.token_hex(32)
app.secret_key = _secret

app.config.update(
    MAX_CONTENT_LENGTH=8 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=bool(os.environ.get("RENDER")),  # Render seteaza RENDER=true
    PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 30,
)

DB_PATH = os.environ.get("YOYOAI_DB_PATH") or "/tmp/yoyoai.db"
RAW_DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()
if RAW_DATABASE_URL.startswith("postgres://"):
    RAW_DATABASE_URL = RAW_DATABASE_URL.replace("postgres://", "postgresql://", 1)

_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED = False

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
# Valoarea "missing" evita o eroare la pornire cand cheia lipseste; chat() verifica separat.
client = OpenAI(
    api_key=GROQ_API_KEY or "missing",
    base_url="https://api.groq.com/openai/v1",
    timeout=60,
)

FOUNDER_EMAIL = "fondator@yoyoai.com"
FOUNDER_PASSWORD = (os.environ.get("FOUNDER_PASSWORD") or "").strip()
FOUNDER_NAME = "Radut Yanys Andrei"
DEFAULT_WELCOME = "Salut! Sunt yoyoAI. Cu ce te pot ajuta azi?"
DEFAULT_MAINT = "Site-ul este in mentenanta. Revenim in curand!"
ROLES = ("member", "staff", "moderator")
DEFAULT_SYSTEM_PROMPT = (
    "Esti yoyoAI, un asistent conversational prietenos, clar si util. "
    "Raspunzi in limba in care scrie utilizatorul (de obicei romana), natural si complet."
)
TEXT_MODEL = os.environ.get("GROQ_TEXT_MODEL") or "openai/gpt-oss-120b"
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct"

MIN_PASSWORD_LEN = 8
MAX_MSG_CHARS = 4000
MAX_ATT_TEXT_CHARS = 20000
MAX_IMAGE_CHARS = 6_000_000
EMAIL_RE = re.compile(r"^[a-z0-9._-]{2,40}@yoyoai\.com$")
IMAGE_DATA_RE = re.compile(r"^data:image/(png|jpe?g|webp|gif);base64,")

CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: https:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)


# ---------------------------------------------------------------------------
# Limitare cereri (in memorie; merge corect cu un singur worker gunicorn)
# ---------------------------------------------------------------------------
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS = {}


def _prune(key, window, now):
    hits = [t for t in _RATE_BUCKETS.get(key, []) if now - t < window]
    _RATE_BUCKETS[key] = hits
    return hits


def is_limited(key, limit, window):
    """True daca s-a atins limita (nu inregistreaza nimic)."""
    with _RATE_LOCK:
        return len(_prune(key, window, time.time())) >= limit


def record_hit(key, window):
    with _RATE_LOCK:
        now = time.time()
        hits = _prune(key, window, now)
        hits.append(now)
        if len(_RATE_BUCKETS) > 5000:
            for k in [k for k, v in _RATE_BUCKETS.items() if not v or now - v[-1] > 86400]:
                _RATE_BUCKETS.pop(k, None)


def clear_hits(key):
    with _RATE_LOCK:
        _RATE_BUCKETS.pop(key, None)


def check_and_record(key, limit, window):
    """True daca e peste limita; altfel inregistreaza cererea."""
    if is_limited(key, limit, window):
        return True
    record_hit(key, window)
    return False


def client_ip():
    xff = request.headers.get("X-Forwarded-For", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.remote_addr or "unknown"


# ---------------------------------------------------------------------------
# Baza de date
# ---------------------------------------------------------------------------
def using_pg():
    return RAW_DATABASE_URL.startswith("postgresql://")


class DBWrapper:
    def __init__(self, conn, is_pg):
        self.conn = conn
        self.is_pg = is_pg

    def execute(self, query, params=()):
        sql = query.replace("?", "%s") if self.is_pg else query
        cur = self.conn.cursor()
        cur.execute(sql, params)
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
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, row))


def _rows_to_dicts(cur, rows):
    if not rows:
        return []
    if isinstance(rows[0], sqlite3.Row):
        return [dict(r) for r in rows]
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in rows]


def _connect_sqlite():
    folder = os.path.dirname(DB_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return DBWrapper(conn, False)


def _connect_db():
    # Daca DATABASE_URL este setat, NU mai trecem in tacere pe SQLite:
    # ar face ca datele sa se imparta in doua baze si sa se piarda.
    if using_pg():
        import psycopg2

        try:
            conn = psycopg2.connect(RAW_DATABASE_URL, connect_timeout=10)
        except Exception:
            log.exception("Nu ma pot conecta la Postgres (DATABASE_URL).")
            raise
        return DBWrapper(conn, True)
    return _connect_sqlite()


def _apply_schema(db):
    if db.is_pg:
        pk = "SERIAL PRIMARY KEY"
        fb = "BOOLEAN NOT NULL DEFAULT FALSE"
        fk_conv = ""
        fk_msg = ""
    else:
        pk = "INTEGER PRIMARY KEY AUTOINCREMENT"
        fb = "INTEGER NOT NULL DEFAULT 0"
        fk_conv = ", FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE"
        fk_msg = (
            ", FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE"
            ", FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE"
        )

    q_users = (
        f"CREATE TABLE IF NOT EXISTS users ("
        f"id {pk}, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL, "
        f"password_hash TEXT NOT NULL, is_founder {fb}, "
        f"created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    q_convs = (
        f"CREATE TABLE IF NOT EXISTS conversations ("
        f"id {pk}, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, "
        f"title TEXT NOT NULL DEFAULT 'Conversatie noua', "
        f"updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP{fk_conv})"
    )
    q_msgs = (
        f"CREATE TABLE IF NOT EXISTS messages ("
        f"id {pk}, "
        f"conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE, "
        f"user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, "
        f"role TEXT NOT NULL, content TEXT NOT NULL, "
        f"attachment_name TEXT DEFAULT '', image_data TEXT DEFAULT '', "
        f"created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP{fk_msg})"
    )
    q_settings = (
        "CREATE TABLE IF NOT EXISTS app_settings ("
        "setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL)"
    )
    q_gchat = (
        f"CREATE TABLE IF NOT EXISTS global_chat ("
        f"id {pk}, author TEXT NOT NULL, content TEXT NOT NULL, "
        f"created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    q_v2 = (
        f"CREATE TABLE IF NOT EXISTS admin_v2_items ("
        f"id {pk}, title TEXT NOT NULL, body TEXT NOT NULL, "
        f"created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )

    q_search = (
        f"CREATE TABLE IF NOT EXISTS search_log ("
        f"id {pk}, user_email TEXT NOT NULL, query TEXT NOT NULL, "
        f"created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    q_stats = (
        "CREATE TABLE IF NOT EXISTS site_stats ("
        "day TEXT PRIMARY KEY, visits INTEGER NOT NULL DEFAULT 0, anon INTEGER NOT NULL DEFAULT 0)"
    )
    for stmt in (q_users, q_convs, q_msgs, q_settings, q_gchat, q_v2, q_search, q_stats):
        db.execute(stmt)
    if db.is_pg:
        db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS role TEXT NOT NULL DEFAULT 'member'")
    else:
        cols = [r[1] for r in db.execute("PRAGMA table_info(users)").fetchall()]
        if "role" not in cols:
            db.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'member'")
    db.commit()


def _insert_id(db, query, params):
    if db.is_pg:
        cur = db.execute(query + " RETURNING id", params)
        return cur.fetchone()[0]
    cur = db.execute(query, params)
    return cur.lastrowid


def seed_founder_and_settings(db):
    f_val = True if db.is_pg else 1
    row = db.execute(
        "SELECT id, password_hash FROM users WHERE email = ?", (FOUNDER_EMAIL,)
    ).fetchone()

    if FOUNDER_PASSWORD:
        if not row:
            fid = _insert_id(
                db,
                "INSERT INTO users (email, name, password_hash, is_founder) VALUES (?, ?, ?, ?)",
                (FOUNDER_EMAIL, FOUNDER_NAME, generate_password_hash(FOUNDER_PASSWORD), f_val),
            )
            db.execute(
                "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
                (fid, "Conversatie fondator"),
            )
        elif not check_password_hash(row[1], FOUNDER_PASSWORD):
            # Parola din variabila FOUNDER_PASSWORD este sursa de adevar:
            # daca ai schimbat-o pe Render, se aplica la urmatoarea pornire.
            db.execute(
                "UPDATE users SET password_hash = ?, is_founder = ? WHERE email = ?",
                (generate_password_hash(FOUNDER_PASSWORD), f_val, FOUNDER_EMAIL),
            )
            log.info("Parola fondatorului a fost actualizata din FOUNDER_PASSWORD.")
    elif not row:
        log.warning("FOUNDER_PASSWORD nu este setat: contul de fondator NU a fost creat.")

    defaults = {
        "welcome_msg": DEFAULT_WELCOME,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "announcement": "",
        "maintenance": "0",
        "maintenance_msg": DEFAULT_MAINT,
    }
    for key, val in defaults.items():
        if not db.execute("SELECT setting_key FROM app_settings WHERE setting_key = ?", (key,)).fetchone():
            db.execute(
                "INSERT INTO app_settings (setting_key, setting_value) VALUES (?, ?)",
                (key, val),
            )
    db.commit()


def init_db():
    global _DB_INITIALIZED
    if _DB_INITIALIZED:
        return
    with _DB_INIT_LOCK:
        if _DB_INITIALIZED:
            return
        db = _connect_db()
        try:
            _apply_schema(db)
            seed_founder_and_settings(db)
            _DB_INITIALIZED = True
            if using_pg():
                log.info("Baza de date: Postgres.")
            else:
                log.warning("Baza de date: SQLite in %s (datele se pierd la repornire pe Render gratuit).", DB_PATH)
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


# ---------------------------------------------------------------------------
# Antete de securitate si erori JSON
# ---------------------------------------------------------------------------
@app.after_request
def add_security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    resp.headers.setdefault("Content-Security-Policy", CSP)
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "Fisierul sau imaginea este prea mare (maxim 8 MB)."}), 413


@app.errorhandler(500)
def server_error(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Eroare interna. Incearca din nou."}), 500
    return "Eroare interna.", 500


PWA_FILES = {
    "icon-192.png": "image/png",
    "icon-512.png": "image/png",
    "icon-maskable.png": "image/png",
    "apple-touch-icon.png": "image/png",
    "offline.html": "text/html",
}


@app.get("/sw.js")
def pwa_sw():
    resp = send_from_directory(app.root_path, "sw.js", mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.get("/manifest.webmanifest")
def pwa_manifest():
    return send_from_directory(app.root_path, "manifest.webmanifest", mimetype="application/manifest+json")


@app.get("/pwa/<name>")
def pwa_file(name):
    if name not in PWA_FILES:
        abort(404)
    resp = send_from_directory(app.root_path, name, mimetype=PWA_FILES[name])
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


@app.get("/healthz")
def healthz():
    return "ok", 200


# ---------------------------------------------------------------------------
# Utilitare
# ---------------------------------------------------------------------------
def strip_diacritics(text):
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def get_settings_map():
    out = {
        "welcome_msg": DEFAULT_WELCOME,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "announcement": "",
        "maintenance": "0",
        "maintenance_msg": DEFAULT_MAINT,
    }
    rows = get_db().execute("SELECT setting_key, setting_value FROM app_settings").fetchall()
    for r in rows:
        out[r[0]] = r[1]
    return out


BLOCK_TYPES = {"title", "text", "table", "image", "button", "line", "card"}


def clean_blocks(raw):
    out = []
    for b in (raw if isinstance(raw, list) else [])[:60]:
        if not isinstance(b, dict) or b.get("type") not in BLOCK_TYPES:
            continue
        t = b["type"]
        item = {"type": t, "text": str(b.get("text") or "")[:2000]}
        if t == "card":
            item["title"] = str(b.get("title") or "")[:200]
        if t in ("image", "button"):
            url = str(b.get("url") or "")[:500]
            item["url"] = url if url.startswith("https://") else ""
        if t == "table":
            rows = [[str(c)[:200] for c in r[:8]] for r in (b.get("rows") or [])[:30] if isinstance(r, list)]
            item["rows"] = rows or [["", ""], ["", ""]]
        out.append(item)
    return out


def load_blocks(key="page_blocks"):
    row = get_db().execute("SELECT setting_value FROM app_settings WHERE setting_key = ?", (key,)).fetchone()
    if not row:
        return None
    try:
        return clean_blocks(json.loads(row[0]))
    except ValueError:
        return None


def user_role(row):
    return "admin" if check_is_founder(row) else (row.get("role") or "member")


def maintenance_state():
    s = get_settings_map()
    return s.get("maintenance") == "1", s.get("maintenance_msg") or DEFAULT_MAINT


def record_visit(db, anon):
    day = time.strftime("%Y-%m-%d", time.gmtime())
    a = 1 if anon else 0
    try:
        cur = db.execute("UPDATE site_stats SET visits = visits + 1, anon = anon + ? WHERE day = ?", (a, day))
        if cur.rowcount == 0:
            db.execute("INSERT INTO site_stats (day, visits, anon) VALUES (?, 1, ?)", (day, a))
        db.commit()
    except Exception:
        try:
            db.conn.rollback()
        except Exception:
            pass


def collect_stats(db):
    def one(q, p=()):
        r = db.execute(q, p).fetchone()
        return int(r[0] or 0) if r else 0

    day = time.strftime("%Y-%m-%d", time.gmtime())
    return {
        "users": one("SELECT COUNT(*) FROM users"),
        "members": one("SELECT COUNT(*) FROM users WHERE role = 'member' AND email <> ?", (FOUNDER_EMAIL,)),
        "staff": one("SELECT COUNT(*) FROM users WHERE role = 'staff'"),
        "moderators": one("SELECT COUNT(*) FROM users WHERE role = 'moderator'"),
        "conversations": one("SELECT COUNT(*) FROM conversations"),
        "messages": one("SELECT COUNT(*) FROM messages"),
        "visits_today": one("SELECT visits FROM site_stats WHERE day = ?", (day,)),
        "anon_today": one("SELECT anon FROM site_stats WHERE day = ?", (day,)),
        "visits_total": one("SELECT SUM(visits) FROM site_stats"),
        "anon_total": one("SELECT SUM(anon) FROM site_stats"),
    }


def get_global_chat_messages(limit=30):
    cur = get_db().execute(
        "SELECT id, author, content, created_at FROM global_chat ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = _rows_to_dicts(cur, cur.fetchall())
    rows.reverse()
    return rows


def normalize_email(raw):
    c = (raw or "").strip().lower()
    if c and "@" not in c:
        return f"{c}@yoyoai.com"
    return c


def make_title_from_text(text):
    c = re.sub(r"\s+", " ", (text or "").strip())
    if not c:
        return "Conversatie noua"
    if len(c) <= 38:
        return c
    return c[:38].rstrip() + "..."


def check_is_founder(row):
    if not row:
        return False
    email_low = str(row.get("email") or "").strip().lower()
    return bool(row.get("is_founder")) or (email_low == FOUNDER_EMAIL)


def get_current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    cur = get_db().execute(
        "SELECT id, email, name, is_founder, role FROM users WHERE id = ?",
        (uid,),
    )
    row = _row_to_dict(cur, cur.fetchone())
    if not row:
        session.clear()
        return None
    return {
        "id": row["id"],
        "email": row["email"],
        "name": row["name"],
        "is_founder": check_is_founder(row),
        "role": user_role(row),
    }


def login_required_api(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        u = get_current_user()
        if not u:
            return jsonify({"error": "Autentificare necesara.", "auth_required": True}), 401
        on, msg = maintenance_state()
        if on and not u["is_founder"]:
            return jsonify({"error": msg, "maintenance": True}), 503
        g.current_user = u
        return fn(*args, **kwargs)

    return wrapper


def founder_required_api(fn):
    @wraps(fn)
    @login_required_api
    def wrapper(*args, **kwargs):
        if not g.current_user.get("is_founder"):
            return jsonify({"error": "Acces interzis."}), 403
        return fn(*args, **kwargs)

    return wrapper


def ensure_user_conversation(user_id, conv_id=None):
    db = get_db()
    if conv_id is not None:
        try:
            cur = db.execute(
                "SELECT id, title, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                (int(conv_id), user_id),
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

    nid = _insert_id(
        db,
        "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
        (user_id, "Conversatie noua"),
    )
    db.commit()
    cur2 = db.execute("SELECT id, title, updated_at FROM conversations WHERE id = ?", (nid,))
    return _row_to_dict(cur2, cur2.fetchone())


def get_conversation_messages(user_id, conv_id):
    cur = get_db().execute(
        "SELECT id, role, content, attachment_name, image_data FROM messages WHERE conversation_id = ? AND user_id = ? ORDER BY id ASC",
        (conv_id, user_id),
    )
    return [
        {
            "id": r["id"],
            "role": r["role"],
            "content": r["content"],
            "attachment_name": r.get("attachment_name") or "",
            "image_data": r.get("image_data") or "",
        }
        for r in _rows_to_dicts(cur, cur.fetchall())
    ]


# ---------------------------------------------------------------------------
# Cautare web si generare imagini
# ---------------------------------------------------------------------------
def search_web_and_youtube(query):
    parts = []
    q_low = query.lower()
    if any(w in q_low for w in ("youtube", "video", "muzica")):
        yt_url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
        parts.append(f"[YouTube] {yt_url}")

    try:
        r = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=6,
            headers={"User-Agent": "yoyoAI/1.0"},
        )
        if r.ok:
            d = r.json()
            if d.get("AbstractText"):
                parts.append(f"[Web] {d.get('Heading', '')}: {d['AbstractText']} ({d.get('AbstractURL', '')})")
            for rel in (d.get("RelatedTopics") or [])[:4]:
                if isinstance(rel, dict) and rel.get("Text"):
                    parts.append(f"[Web] {rel['Text']} ({rel.get('FirstURL', '')})")
    except Exception:
        pass

    clean_q = (
        re.sub(r"\b(cauta|pe wikipedia|wikipedia|despre|cine este|ce este)\b", "", query, flags=re.I).strip()
        or query
    )
    for lang in ("ro", "en"):
        try:
            r = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={"action": "query", "list": "search", "srsearch": clean_q, "format": "json", "srlimit": 2},
                timeout=6,
                headers={"User-Agent": "yoyoAI/1.0"},
            )
            if r.ok:
                items = r.json().get("query", {}).get("search", [])
                if items:
                    for it in items:
                        snip = re.sub(r"<[^>]+>", "", it.get("snippet", ""))
                        parts.append(f"[Wiki {lang.upper()}] {it.get('title', '')}: {snip}")
                    break
        except Exception:
            continue

    return "\n".join(parts).strip()


SEARCH_RE = re.compile(
    r"\b(cauta|pe net|pe internet|google|youtube|wikipedia|stiri|vremea|pretul|pret|cine e|cine este)\b"
)
IMG_NOUN_RE = re.compile(r"\b(poza|poze|imagine|imagini|desen|ilustratie|logo|picture|image|drawing)\b")
IMG_VERB_RE = re.compile(r"\b(genereaza|creaza|deseneaza|fa|fa-mi|arata-mi|generate|create|draw|make)\b")
DRAW_RE = re.compile(r"\b(deseneaza|draw)\b")


def wants_search(t):
    return bool(SEARCH_RE.search(strip_diacritics((t or "").lower())))


def wants_image_generation(t, has_image=False):
    # Daca utilizatorul a atasat o imagine, vrea de obicei analiza, nu generare.
    if has_image:
        return False
    low = strip_diacritics((t or "").lower())
    if DRAW_RE.search(low):
        return True
    return bool(IMG_NOUN_RE.search(low) and IMG_VERB_RE.search(low))


def generate_image_data_uri(prompt):
    stripped = re.sub(
        r"\b(genereaza|creaza|deseneaza|fa|o|un|cu|imagine|imagini|poza|te rog)\b",
        " ",
        prompt or "",
        flags=re.I,
    )
    clean_p = re.sub(r"\s+", " ", stripped).strip(" ,.-") or (prompt or "futuristic robot").strip()

    hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or "").strip()
    if hf:
        try:
            r = requests.post(
                "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell",
                headers={"Authorization": f"Bearer {hf}"},
                json={"inputs": clean_p},
                timeout=35,
            )
            ctype = r.headers.get("content-type", "")
            if r.ok and ctype.startswith("image/"):
                b64 = base64.b64encode(r.content).decode()
                return f"data:{ctype};base64,{b64}", f"Imagine generata pentru: {clean_p}"
        except Exception:
            pass

    try:
        seed = secrets.randbelow(999999) + 1
        enc = urllib.parse.quote(clean_p)
        url = f"https://image.pollinations.ai/prompt/{enc}?width=768&height=512&nologo=true&seed={seed}"
        r = requests.get(url, timeout=25, headers={"User-Agent": "yoyoAI/1.0"})
        ctype = r.headers.get("content-type", "")
        if r.ok and ctype.startswith("image/"):
            b64 = base64.b64encode(r.content).decode()
            return f"data:{ctype};base64,{b64}", f"Imagine generata pentru: {clean_p}"
        if r.ok:
            return url, f"Imagine generata pentru: {clean_p}"
    except Exception:
        pass

    lbl = re.sub(r"[<>&\"']", "", clean_p[:46])
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">'
        '<rect width="640" height="360" rx="20" fill="#132238"/>'
        '<circle cx="320" cy="145" r="52" fill="#0f172a" stroke="#2dd4bf" stroke-width="4"/>'
        '<text x="320" y="242" text-anchor="middle" fill="#f8fafc" font-family="sans-serif" font-size="20">yoyoAI Studio</text>'
        f'<text x="320" y="274" text-anchor="middle" fill="#99f6e4" font-family="sans-serif" font-size="14">{lbl}</text>'
        "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode(), f"Schita locala pentru: {clean_p}"


# ---------------------------------------------------------------------------
# Pagini si autentificare
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    init_db()
    record_visit(get_db(), not session.get("user_id"))
    s = get_settings_map()
    return render_template(
        "index.html",
        welcome_msg=s.get("welcome_msg", DEFAULT_WELCOME),
        announcement=s.get("announcement", ""),
    )


@app.post("/api/auth/register")
def api_register():
    if check_and_record(f"reg:{client_ip()}", 5, 3600):
        return jsonify({"error": "Prea multe conturi create de pe aceasta conexiune. Incearca mai tarziu."}), 429
    on, msg = maintenance_state()
    if on:
        return jsonify({"error": msg, "maintenance": True}), 503

    data = request.get_json(silent=True) or {}
    email = normalize_email(data.get("email") or "")
    name = (data.get("name") or "").strip()[:60]
    pw = data.get("password") or ""

    if email == FOUNDER_EMAIL:
        return jsonify({"error": "Aceasta adresa este rezervata."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"error": "Adresa invalida. Foloseste nume@yoyoai.com (litere, cifre, . _ -)."}), 400
    if len(pw) < MIN_PASSWORD_LEN:
        return jsonify({"error": f"Parola trebuie sa aiba minim {MIN_PASSWORD_LEN} caractere."}), 400
    if len(pw) > 200:
        return jsonify({"error": "Parola este prea lunga."}), 400
    if not name:
        name = email.split("@")[0].replace(".", " ").replace("_", " ").title()

    db = get_db()
    if db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone():
        return jsonify({"error": "Contul exista deja."}), 409

    f_val = False if db.is_pg else 0
    try:
        uid = _insert_id(
            db,
            "INSERT INTO users (email, name, password_hash, is_founder) VALUES (?, ?, ?, ?)",
            (email, name, generate_password_hash(pw), f_val),
        )
    except Exception as exc:
        if "unique" in str(exc).lower() or "integrity" in type(exc).__name__.lower():
            return jsonify({"error": "Contul exista deja."}), 409
        raise
    cid = _insert_id(
        db,
        "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
        (uid, "Conversatie noua"),
    )
    db.commit()
    session.clear()
    session.permanent = True
    session["user_id"] = uid
    return jsonify({
        "ok": True,
        "user": {"id": uid, "email": email, "name": name, "is_founder": False, "role": "member"},
        "active_conversation_id": cid,
    })


@app.post("/api/auth/login")
def api_login():
    data = request.get_json(silent=True) or {}
    email = normalize_email(data.get("email") or "")
    pw = data.get("password") or ""

    if not email or not pw:
        return jsonify({"error": "Completeaza adresa si parola."}), 400

    ip_key = f"loginip:{client_ip()}"
    mail_key = f"login:{email}"
    if is_limited(mail_key, 8, 900) or is_limited(ip_key, 30, 900):
        return jsonify({"error": "Prea multe incercari esuate. Mai incearca peste 15 minute."}), 429

    cur = get_db().execute(
        "SELECT id, email, name, password_hash, is_founder, role FROM users WHERE email = ?",
        (email,),
    )
    row = _row_to_dict(cur, cur.fetchone())
    if not row or not check_password_hash(row["password_hash"], pw):
        record_hit(mail_key, 900)
        record_hit(ip_key, 900)
        return jsonify({"error": "Adresa sau parola incorecta."}), 401

    clear_hits(mail_key)
    on, msg = maintenance_state()
    if on and not check_is_founder(row):
        return jsonify({"error": msg, "maintenance": True}), 503
    session.clear()
    session.permanent = True
    session["user_id"] = row["id"]
    conv = ensure_user_conversation(row["id"])
    return jsonify({
        "ok": True,
        "user": {
            "id": row["id"],
            "email": row["email"],
            "name": row["name"],
            "is_founder": check_is_founder(row),
            "role": user_role(row),
        },
        "active_conversation_id": conv["id"],
    })


@app.post("/api/auth/logout")
def api_logout():
    session.clear()
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Conversatii
# ---------------------------------------------------------------------------
def _list_conversations_rows(db, uid):
    cur = db.execute(
        "SELECT c.id, c.title, c.updated_at, "
        "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
        "FROM conversations c WHERE c.user_id = ? ORDER BY c.updated_at DESC, c.id DESC",
        (uid,),
    )
    return _rows_to_dicts(cur, cur.fetchall())


@app.get("/api/conversations")
@login_required_api
def list_conversations():
    uid = g.current_user["id"]
    db = get_db()
    active = ensure_user_conversation(uid)  # intai ne asiguram ca exista una, apoi listam
    s = get_settings_map()
    return jsonify({
        "user": g.current_user,
        "conversations": _list_conversations_rows(db, uid),
        "active_conversation": active,
        "messages": get_conversation_messages(uid, active["id"]),
        "global_chat": get_global_chat_messages(30),
        "welcome_msg": s.get("welcome_msg", DEFAULT_WELCOME),
        "announcement": s.get("announcement", ""),
        "blocks": load_blocks(),
        "chat_blocks": load_blocks("chat_blocks"),
    })


@app.post("/api/conversations")
@login_required_api
def create_conversation():
    uid = g.current_user["id"]
    db = get_db()
    nid = _insert_id(
        db,
        "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
        (uid, "Conversatie noua"),
    )
    db.commit()
    cur2 = db.execute("SELECT id, title, updated_at FROM conversations WHERE id = ?", (nid,))
    return jsonify({"conversation": _row_to_dict(cur2, cur2.fetchone()), "messages": []})


@app.get("/api/conversations/<int:conv_id>")
@login_required_api
def get_conversation(conv_id):
    uid = g.current_user["id"]
    cur = get_db().execute(
        "SELECT id, title, updated_at FROM conversations WHERE id = ? AND user_id = ?",
        (conv_id, uid),
    )
    conv = _row_to_dict(cur, cur.fetchone())
    if not conv:
        return jsonify({"error": "Conversatia nu a fost gasita."}), 404
    return jsonify({"conversation": conv, "messages": get_conversation_messages(uid, conv_id)})


@app.delete("/api/conversations/<int:conv_id>")
@login_required_api
def delete_conversation(conv_id):
    uid = g.current_user["id"]
    db = get_db()
    if not db.execute("SELECT id FROM conversations WHERE id = ? AND user_id = ?", (conv_id, uid)).fetchone():
        return jsonify({"error": "Conversatia nu exista."}), 404
    db.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conv_id, uid))
    db.commit()
    nxt = ensure_user_conversation(uid)
    return jsonify({
        "ok": True,
        "conversations": _list_conversations_rows(db, uid),
        "active_conversation": nxt,
        "messages": get_conversation_messages(uid, nxt["id"]),
    })


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
@app.post("/api/chat")
@login_required_api
def chat():
    uid = g.current_user["id"]

    if check_and_record(f"chat:{uid}", 20, 60) or check_and_record(f"chatday:{uid}", 300, 86400):
        return jsonify({"reply": "Ai trimis prea multe mesaje intr-un timp scurt. Asteapta putin si incearca din nou."})

    data = request.get_json(silent=True) or {}
    msg = (data.get("message") or "").strip()
    att_name = (data.get("attachment_name") or "").strip()[:120]
    att_txt = (data.get("attachment_text") or "").strip()[:MAX_ATT_TEXT_CHARS]
    img = (data.get("image_data") or "").strip()

    if not msg and not att_name and not img:
        return jsonify({"reply": "Scrie un mesaj sau ataseaza o imagine/fisier."})
    if len(msg) > MAX_MSG_CHARS:
        return jsonify({"reply": f"Mesajul este prea lung (maxim {MAX_MSG_CHARS} de caractere)."})
    if img and (len(img) > MAX_IMAGE_CHARS or not IMAGE_DATA_RE.match(img)):
        return jsonify({"reply": "Imaginea nu este acceptata (foloseste PNG, JPG, WEBP sau GIF, sub ~4 MB)."})

    eff = msg or (f"Analizeaza atasamentul: {att_name}" if att_name else "Analizeaza imaginea.")
    conv = ensure_user_conversation(uid, data.get("conversation_id"))
    cid = conv["id"]
    db = get_db()
    existing = get_conversation_messages(uid, cid)

    db.execute(
        "INSERT INTO messages (conversation_id, user_id, role, content, attachment_name, image_data) "
        "VALUES (?, ?, 'user', ?, ?, ?)",
        (cid, uid, eff, att_name, img),
    )
    if not existing or conv["title"] in ("Conversatie noua", "Conversație nouă"):
        new_title = make_title_from_text(eff)
    else:
        new_title = conv["title"]

    db.execute(
        "UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ? AND user_id = ?",
        (new_title, cid, uid),
    )
    db.commit()

    if wants_image_generation(eff, has_image=bool(img)):
        gen_img, reply = generate_image_data_uri(eff)
        db.execute(
            "INSERT INTO messages (conversation_id, user_id, role, content, attachment_name, image_data) "
            "VALUES (?, ?, 'assistant', ?, '', ?)",
            (cid, uid, reply, gen_img),
        )
        db.commit()
        cur_c = db.execute("SELECT id, title, updated_at FROM conversations WHERE id = ?", (cid,))
        return jsonify({
            "reply": reply,
            "image_data": gen_img,
            "conversation": _row_to_dict(cur_c, cur_c.fetchone()),
        })

    do_search = wants_search(eff)
    if do_search:
        db.execute("INSERT INTO search_log (user_email, query) VALUES (?, ?)", (g.current_user["email"], eff[:300]))
        db.commit()
    search_ctx = search_web_and_youtube(eff) if do_search else ""
    store_reply = True
    if not GROQ_API_KEY:
        reply = "Cheia GROQ_API_KEY nu este configurata pe server." + ("\n\n" + search_ctx if search_ctx else "")
        store_reply = False
    else:
        sys_p = get_settings_map().get("system_prompt") or DEFAULT_SYSTEM_PROMPT
        extra = []
        if att_txt:
            extra.append(f"Continut fisier ({att_name}):\n{att_txt[:8000]}")
        if search_ctx:
            extra.append(f"Rezultate cautare:\n{search_ctx[:4000]}")
        prompt = eff + ("\n\n" + "\n\n".join(extra) if extra else "")

        try:
            if img:
                user_parts = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": img}}]
                comp = client.chat.completions.create(
                    model=VISION_MODEL,
                    messages=[
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_parts},
                    ],
                    temperature=0.7,
                    max_completion_tokens=4096,
                )
            else:
                hist = [
                    {"role": m["role"], "content": m["content"]}
                    for m in existing[-16:]
                    if m["role"] in ("user", "assistant") and (m["content"] or "").strip()
                ]
                payload_msgs = [{"role": "system", "content": sys_p}] + hist + [{"role": "user", "content": prompt}]
                comp = client.chat.completions.create(
                    model=TEXT_MODEL,
                    messages=payload_msgs,
                    temperature=0.8,
                    max_completion_tokens=8192,
                )
            reply = (comp.choices[0].message.content or "").strip() or "Am notat."
        except Exception:
            log.exception("Eroare la apelul catre modelul AI")
            reply = "Intrerupere temporara la model. Mai incearca o data."
            store_reply = False  # nu salvam erorile in istoricul conversatiei

    if store_reply:
        db.execute(
            "INSERT INTO messages (conversation_id, user_id, role, content) VALUES (?, ?, 'assistant', ?)",
            (cid, uid, reply),
        )
        db.execute(
            "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ? AND user_id = ?",
            (cid, uid),
        )
        db.commit()
    cur_c = db.execute("SELECT id, title, updated_at FROM conversations WHERE id = ?", (cid,))
    return jsonify({"reply": reply, "conversation": _row_to_dict(cur_c, cur_c.fetchone())})


# ---------------------------------------------------------------------------
# Admin (toate rutele verifica pe server ca utilizatorul este fondator)
# ---------------------------------------------------------------------------
@app.get("/api/admin/overview")
@founder_required_api
def admin_overview():
    db = get_db()
    cur_u = db.execute(
        "SELECT u.id, u.email, u.name, u.is_founder, u.role, u.created_at, "
        "(SELECT COUNT(*) FROM conversations c WHERE c.user_id = u.id) AS conv_count "
        "FROM users u ORDER BY u.id ASC"
    )
    users = _rows_to_dicts(cur_u, cur_u.fetchall())
    cur_c = db.execute(
        "SELECT c.id, c.title, c.updated_at, u.email AS user_email "
        "FROM conversations c JOIN users u ON u.id = c.user_id "
        "ORDER BY c.updated_at DESC, c.id DESC LIMIT 50"
    )
    return jsonify({
        "users": users,
        "total_users": len(users),
        "conversations": _rows_to_dicts(cur_c, cur_c.fetchall()),
        "global_chat": get_global_chat_messages(50),
        "settings": get_settings_map(),
        "stats": collect_stats(db),
        "searches": _rows_to_dicts(*(lambda c: (c, c.fetchall()))(
            db.execute("SELECT user_email, query, created_at FROM search_log ORDER BY id DESC LIMIT 50"))),
    })


@app.post("/api/admin/global-chat")
@founder_required_api
def admin_post_global_chat():
    data = request.get_json(silent=True) or {}
    content = (data.get("content") or "").strip()[:1000]
    if not content:
        return jsonify({"error": "Scrie un mesaj global."}), 400
    db = get_db()
    author_name = g.current_user["name"] or "Fondator"
    _insert_id(db, "INSERT INTO global_chat (author, content) VALUES (?, ?)", (author_name, content))
    db.commit()
    return jsonify({"ok": True, "global_chat": get_global_chat_messages(50)})


@app.delete("/api/admin/global-chat/<int:msg_id>")
@founder_required_api
def admin_delete_global_chat(msg_id):
    db = get_db()
    db.execute("DELETE FROM global_chat WHERE id = ?", (msg_id,))
    db.commit()
    return jsonify({"ok": True, "global_chat": get_global_chat_messages(50)})


@app.get("/api/admin/v2")
@founder_required_api
def admin_v2_get():
    db = get_db()
    total_users = db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    total_convs = db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    total_msgs = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    cur_items = db.execute("SELECT id, title, body, created_at FROM admin_v2_items ORDER BY id DESC")
    return jsonify({
        "stats": {
            "total_users": total_users,
            "total_conversations": total_convs,
            "total_messages": total_msgs,
        },
        "items": _rows_to_dicts(cur_items, cur_items.fetchall()),
    })


@app.post("/api/admin/v2/items")
@founder_required_api
def admin_v2_add_item():
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "").strip()[:120] or "Element nou"
    body = (data.get("body") or "").strip()[:4000]
    if not body:
        return jsonify({"error": "Completeaza continutul."}), 400
    db = get_db()
    _insert_id(
        db,
        "INSERT INTO admin_v2_items (title, body) VALUES (?, ?)",
        (title, body),
    )
    db.commit()
    cur_items = db.execute("SELECT id, title, body, created_at FROM admin_v2_items ORDER BY id DESC")
    return jsonify({"ok": True, "items": _rows_to_dicts(cur_items, cur_items.fetchall())})


@app.delete("/api/admin/v2/items/<int:item_id>")
@founder_required_api
def admin_v2_delete_item(item_id):
    db = get_db()
    db.execute("DELETE FROM admin_v2_items WHERE id = ?", (item_id,))
    db.commit()
    cur_items = db.execute("SELECT id, title, body, created_at FROM admin_v2_items ORDER BY id DESC")
    return jsonify({"ok": True, "items": _rows_to_dicts(cur_items, cur_items.fetchall())})


@app.delete("/api/admin/users/<int:target_user_id>")
@founder_required_api
def admin_delete_user(target_user_id):
    db = get_db()
    cur = db.execute("SELECT id, email FROM users WHERE id = ?", (target_user_id,))
    row = _row_to_dict(cur, cur.fetchone())
    if not row:
        return jsonify({"error": "Utilizatorul nu exista."}), 404
    if str(row["email"]).lower() == FOUNDER_EMAIL:
        return jsonify({"error": "Contul fondatorului nu poate fi sters."}), 400
    db.execute("DELETE FROM users WHERE id = ?", (target_user_id,))
    db.commit()
    return jsonify({"ok": True})


@app.delete("/api/admin/conversations/<int:target_conv_id>")
@founder_required_api
def admin_delete_conversation(target_conv_id):
    db = get_db()
    db.execute("DELETE FROM conversations WHERE id = ?", (target_conv_id,))
    db.commit()
    return jsonify({"ok": True})


@app.get("/api/status")
def api_status():
    s = get_settings_map()
    return jsonify({
        "maintenance": s.get("maintenance") == "1",
        "message": s.get("maintenance_msg") or DEFAULT_MAINT,
        "announcement": s.get("announcement", ""),
    })


@app.post("/api/admin/users/<int:target_id>/role")
@founder_required_api
def admin_set_role(target_id):
    role = (request.get_json(silent=True) or {}).get("role")
    if role not in ROLES:
        return jsonify({"error": "Grad invalid."}), 400
    db = get_db()
    cur = db.execute("SELECT id, email FROM users WHERE id = ?", (target_id,))
    row = _row_to_dict(cur, cur.fetchone())
    if not row:
        return jsonify({"error": "Utilizatorul nu exista."}), 404
    if str(row["email"]).lower() == FOUNDER_EMAIL:
        return jsonify({"error": "Gradul fondatorului nu se schimba."}), 400
    db.execute("UPDATE users SET role = ? WHERE id = ?", (role, target_id))
    db.commit()
    return jsonify({"ok": True})


@app.post("/api/admin/blocks")
@founder_required_api
def admin_save_blocks():
    data = request.get_json(silent=True) or {}
    key = "chat_blocks" if data.get("page") == "chat" else "page_blocks"
    blocks = clean_blocks(data.get("blocks"))
    val = json.dumps(blocks, ensure_ascii=False)
    db = get_db()
    if db.execute("SELECT setting_key FROM app_settings WHERE setting_key = ?", (key,)).fetchone():
        db.execute("UPDATE app_settings SET setting_value = ? WHERE setting_key = ?", (val, key))
    else:
        db.execute("INSERT INTO app_settings (setting_key, setting_value) VALUES (?, ?)", (key, val))
    db.commit()
    return jsonify({"ok": True, "blocks": blocks})


@app.post("/api/admin/settings")
@founder_required_api
def admin_update_settings():
    data = request.get_json(silent=True) or {}
    updates = {
        "welcome_msg": (data.get("welcome_msg") or "").strip()[:500] or DEFAULT_WELCOME,
        "announcement": (data.get("announcement") or "").strip()[:300],
        "system_prompt": (data.get("system_prompt") or "").strip()[:4000] or DEFAULT_SYSTEM_PROMPT,
    }
    if "maintenance" in data:
        updates["maintenance"] = "1" if data.get("maintenance") else "0"
    if "maintenance_msg" in data:
        updates["maintenance_msg"] = (data.get("maintenance_msg") or "").strip()[:300] or DEFAULT_MAINT
    db = get_db()
    for key, val in updates.items():
        if db.execute("SELECT setting_key FROM app_settings WHERE setting_key = ?", (key,)).fetchone():
            db.execute("UPDATE app_settings SET setting_value = ? WHERE setting_key = ?", (val, key))
        else:
            db.execute("INSERT INTO app_settings (setting_key, setting_value) VALUES (?, ?)", (key, val))
    db.commit()
    return jsonify({"ok": True, "settings": updates})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
