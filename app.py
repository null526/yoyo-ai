import os
import re
import secrets
import sqlite3
import threading
from functools import wraps

from flask import Flask, request, jsonify, render_template, session, g
from werkzeug.security import generate_password_hash, check_password_hash
from openai import OpenAI

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)

DB_PATH = os.environ.get("YOYOAI_DB_PATH") or "/tmp/yoyoai.db"
_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED = False

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

SYSTEM_PROMPT = """
Ești yoyoAI, un asistent conversațional prietenos, clar, detaliat și util.
Răspunzi în limba în care scrie utilizatorul (de obicei în limba română).
Scrie natural, cursiv și complet, fără să tai răspunsul brusc.
Regulă importantă de scriere: evită cratimele și liniuțele de unire (de exemplu scrie "sa" în loc de "s-a", "intr-o" sau "într-o" fără cratimă, "il" în loc de "îl" cu cratimă, "ca sa" în loc de "ca să" cu cratimă, și nu folosi liniuțe "-" sau "–" sau "—" pentru a despărți idei sau liste). Folosește paragrafe clare și numerotare simplă (1., 2., 3.) când este nevoie.
Nu folosi marcaje brute precum ** sau ## sau ---. Scrie text curat, ușor de citit.
"""

MODEL_NAME = "openai/gpt-oss-120b"


def _connect_db():
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    global _DB_INITIALIZED
    if _DB_INITIALIZED:
        return
    with _DB_INIT_LOCK:
        if _DB_INITIALIZED:
            return
        conn = _connect_db()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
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
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()
            _DB_INITIALIZED = True
        finally:
            conn.close()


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
    row = db.execute(
        "SELECT id, email, name FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    if not row:
        session.clear()
        return None
    return {"id": row["id"], "email": row["email"], "name": row["name"]}


def login_required_api(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = get_current_user()
        if not user:
            return jsonify({"error": "Autentificare necesară.", "auth_required": True}), 401
        g.current_user = user
        return fn(*args, **kwargs)
    return wrapper


def ensure_user_conversation(user_id: int, conv_id=None):
    db = get_db()
    if conv_id is not None:
        try:
            cid = int(conv_id)
            row = db.execute(
                "SELECT id, title, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                (cid, user_id),
            ).fetchone()
            if row:
                return dict(row)
        except (TypeError, ValueError):
            pass

    latest = db.execute(
        "SELECT id, title, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
        (user_id,),
    ).fetchone()
    if latest:
        return dict(latest)

    cur = db.execute(
        "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
        (user_id, "Conversație nouă"),
    )
    db.commit()
    created = db.execute(
        "SELECT id, title, updated_at FROM conversations WHERE id = ?",
        (cur.lastrowid,),
    ).fetchone()
    return dict(created)


def get_conversation_messages(user_id: int, conv_id: int):
    db = get_db()
    rows = db.execute(
        "SELECT id, role, content, created_at FROM messages WHERE conversation_id = ? AND user_id = ? ORDER BY id ASC",
        (conv_id, user_id),
    ).fetchall()
    return [{"id": r["id"], "role": r["role"], "content": r["content"]} for r in rows]


@app.get("/")
def index():
    return render_template("index.html")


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

        pw_hash = generate_password_hash(password)
        cur = db.execute(
            "INSERT INTO users (email, name, password_hash) VALUES (?, ?, ?)",
            (email, name, pw_hash),
        )
        user_id = cur.lastrowid

        conv_cur = db.execute(
            "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
            (user_id, "Conversație nouă"),
        )
        db.commit()

        session.clear()
        session["user_id"] = user_id

        return jsonify({
            "ok": True,
            "user": {"id": user_id, "email": email, "name": name},
            "active_conversation_id": conv_cur.lastrowid,
        })
    except Exception:
        return jsonify({"error": "Nu s-a putut crea contul acum. Mai încearcă o dată."}), 500


@app.post("/api/auth/login")
def api_login():
    try:
        data = request.get_json(silent=True) or {}
        email = normalize_email(data.get("email") or "")
        password = data.get("password") or ""

        if not email or not password:
            return jsonify({"error": "Completează adresa (ex: nume@yoyoai.com) și parola."}), 400

        db = get_db()
        row = db.execute(
            "SELECT id, email, name, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()

        if not row or not check_password_hash(row["password_hash"], password):
            return jsonify({"error": "Adresă sau parolă incorectă."}), 401

        session.clear()
        session["user_id"] = row["id"]
        conv = ensure_user_conversation(row["id"])

        return jsonify({
            "ok": True,
            "user": {"id": row["id"], "email": row["email"], "name": row["name"]},
            "active_conversation_id": conv["id"],
        })
    except Exception:
        return jsonify({"error": "Nu s-a putut face autentificarea acum. Mai încearcă o dată."}), 500


@app.post("/api/auth/logout")
def api_logout():
    session.clear()
    return jsonify({"ok": True})


@app.get("/api/conversations")
@login_required_api
def list_conversations():
    user_id = g.current_user["id"]
    db = get_db()
    convs = db.execute(
        """
        SELECT c.id, c.title, c.updated_at,
               (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
        FROM conversations c
        WHERE c.user_id = ?
        ORDER BY c.updated_at DESC, c.id DESC
        """,
        (user_id,),
    ).fetchall()

    active = ensure_user_conversation(user_id)
    messages = get_conversation_messages(user_id, active["id"])

    return jsonify({
        "user": g.current_user,
        "conversations": [dict(c) for c in convs],
        "active_conversation": active,
        "messages": messages,
    })


@app.post("/api/conversations")
@login_required_api
def create_conversation():
    user_id = g.current_user["id"]
    db = get_db()
    cur = db.execute(
        "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
        (user_id, "Conversație nouă"),
    )
    db.commit()
    conv = db.execute(
        "SELECT id, title, updated_at FROM conversations WHERE id = ?",
        (cur.lastrowid,),
    ).fetchone()
    return jsonify({"conversation": dict(conv), "messages": []})


@app.get("/api/conversations/<int:conv_id>")
@login_required_api
def get_conversation(conv_id: int):
    user_id = g.current_user["id"]
    db = get_db()
    conv = db.execute(
        "SELECT id, title, updated_at FROM conversations WHERE id = ? AND user_id = ?",
        (conv_id, user_id),
    ).fetchone()
    if not conv:
        return jsonify({"error": "Conversația nu a fost găsită."}), 404

    messages = get_conversation_messages(user_id, conv_id)
    return jsonify({"conversation": dict(conv), "messages": messages})


@app.post("/api/chat")
@login_required_api
def chat():
    user_id = g.current_user["id"]
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    conv_id = data.get("conversation_id")

    if not user_message:
        return jsonify({"reply": "Te rog să îmi scrii un mesaj ca să îți pot răspunde."})

    conv = ensure_user_conversation(user_id, conv_id)
    active_conv_id = conv["id"]

    db = get_db()
    existing_msgs = get_conversation_messages(user_id, active_conv_id)

    db.execute(
        "INSERT INTO messages (conversation_id, user_id, role, content) VALUES (?, ?, 'user', ?)",
        (active_conv_id, user_id, user_message),
    )
    if not existing_msgs or conv["title"] == "Conversație nouă":
        new_title = make_title_from_text(user_message)
        db.execute(
            "UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ? AND user_id = ?",
            (new_title, active_conv_id, user_id),
        )
    else:
        db.execute(
            "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ? AND user_id = ?",
            (active_conv_id, user_id),
        )
    db.commit()

    if not os.environ.get("GROQ_API_KEY"):
        fallback_reply = "Acum îmi pregătesc conexiunea și revin imediat. Te rog să mai încerci o dată într-un minut."
        db.execute(
            "INSERT INTO messages (conversation_id, user_id, role, content) VALUES (?, ?, 'assistant', ?)",
            (active_conv_id, user_id, fallback_reply),
        )
        db.commit()
        updated_conv = dict(db.execute("SELECT id, title, updated_at FROM conversations WHERE id = ?", (active_conv_id,)).fetchone())
        return jsonify({"reply": fallback_reply, "conversation": updated_conv})

    messages_payload = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in existing_msgs[-20:]:
        if item["role"] in ("user", "assistant") and item["content"].strip():
            messages_payload.append({"role": item["role"], "content": item["content"]})
    messages_payload.append({"role": "user", "content": user_message})

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages_payload,
            temperature=0.8,
            max_completion_tokens=8192,
        )
        reply_text = (completion.choices[0].message.content or "").strip()
        if not reply_text:
            reply_text = "Am notat ce ai spus. Hai să detaliem împreună."
    except Exception:
        reply_text = "Am întâmpinat o mică întrerupere temporară. Mai trimite o dată mesajul și continuăm imediat."

    db.execute(
        "INSERT INTO messages (conversation_id, user_id, role, content) VALUES (?, ?, 'assistant', ?)",
        (active_conv_id, user_id, reply_text),
    )
    db.execute(
        "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ? AND user_id = ?",
        (active_conv_id, user_id),
    )
    db.commit()

    updated_conv = dict(
        db.execute("SELECT id, title, updated_at FROM conversations WHERE id = ?", (active_conv_id,)).fetchone()
    )
    return jsonify({"reply": reply_text, "conversation": updated_conv})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
