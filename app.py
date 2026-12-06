import os
import re
import secrets
import sqlite3
import threading
from functools import wraps

from flask import Flask, request, jsonify, session, g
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
WELCOME_MSG = "Salut! Sunt yoyoAI. Cu ce te pot ajuta azi?"

HTML_PAGE = """<!DOCTYPE html>
<html lang="ro">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>yoyoAI</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px 16px 32px;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b0f17;
      color: #f3f4f6;
      min-height: 100vh;
    }
    .founder-badge {
      position: fixed;
      top: 14px;
      right: 20px;
      font-size: 13px;
      color: #e2e8f0;
      background: rgba(17, 24, 39, 0.95);
      border: 1px solid #2b384e;
      padding: 7px 14px;
      border-radius: 999px;
      z-index: 1000;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
    }
    .hidden { display: none !important; }
    .auth-card {
      max-width: 460px;
      margin: 56px auto 0;
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 18px;
      padding: 28px 24px;
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.42);
    }
    .auth-top { text-align: center; margin-bottom: 20px; }
    .auth-avatar {
      width: 68px;
      height: 68px;
      border-radius: 20px;
      margin: 0 auto 12px;
      background: linear-gradient(135deg, #2563eb, #06b6d4);
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 10px 26px rgba(37, 99, 235, 0.35);
    }
    .auth-avatar svg { width: 42px; height: 42px; }
    .auth-top h1 { margin: 0 0 6px; font-size: 28px; }
    .auth-top p { margin: 0; color: #9ca3af; font-size: 14px; line-height: 1.5; }
    .tabs-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      background: #0b0f17;
      padding: 5px;
      border-radius: 12px;
      margin-bottom: 18px;
      border: 1px solid #1f2937;
    }
    .tab-btn {
      padding: 10px;
      border: none;
      border-radius: 9px;
      background: transparent;
      color: #9ca3af;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
    }
    .tab-btn.active { background: #2563eb; color: #ffffff; }
    .field { margin-bottom: 14px; }
    .field label { display: block; margin-bottom: 6px; font-size: 13px; color: #cbd5e1; }
    .field input {
      width: 100%;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid #374151;
      background: #0b0f17;
      color: #f9fafb;
      font-size: 15px;
    }
    .field input:focus { outline: none; border-color: #3b82f6; }
    .auth-submit {
      width: 100%;
      padding: 13px;
      border-radius: 11px;
      border: none;
      background: #2563eb;
      color: #ffffff;
      font-weight: 600;
      font-size: 15px;
      cursor: pointer;
      margin-top: 4px;
    }
    .auth-submit:hover:not(:disabled) { background: #1d4ed8; }
    .auth-feedback {
      margin-top: 12px;
      font-size: 13px;
      color: #fca5a5;
      min-height: 18px;
      text-align: center;
    }
    .app-shell { max-width: 1120px; margin: 34px auto 0; }
    .header-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      margin-bottom: 16px;
      flex-wrap: wrap;
    }
    .brand-box { display: flex; align-items: center; gap: 14px; }
    .yoyo-avatar {
      width: 54px;
      height: 54px;
      border-radius: 16px;
      background: linear-gradient(135deg, #2563eb, #06b6d4);
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      box-shadow: 0 8px 24px rgba(37, 99, 235, 0.35);
    }
    .yoyo-avatar svg { width: 34px; height: 34px; }
    h1 { margin: 0; font-size: 28px; }
    .subtitle { margin: 4px 0 0; color: #9ca3af; font-size: 14px; }
    .actions-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .account-pill {
      background: #111827;
      border: 1px solid #263042;
      padding: 8px 13px;
      border-radius: 10px;
      font-size: 13px;
      color: #e5e7eb;
    }
    .btn-secondary {
      background: #1f2937;
      color: #e5e7eb;
      border: 1px solid #374151;
      border-radius: 10px;
      padding: 9px 13px;
      cursor: pointer;
      font-size: 13px;
    }
    .btn-secondary:hover { background: #2b3648; }
    .workspace-grid {
      display: grid;
      grid-template-columns: 280px 1fr;
      gap: 16px;
      align-items: stretch;
    }
    @media (max-width: 820px) { .workspace-grid { grid-template-columns: 1fr; } }
    .sidebar {
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 16px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      max-height: 70vh;
    }
    .sidebar-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .sidebar-title { font-size: 14px; font-weight: 600; color: #e2e8f0; }
    .new-chat-btn {
      background: #2563eb;
      color: #ffffff;
      border: none;
      border-radius: 9px;
      padding: 7px 11px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .new-chat-btn:hover { background: #1d4ed8; }
    .conv-list {
      display: flex;
      flex-direction: column;
      gap: 7px;
      overflow-y: auto;
      padding-right: 2px;
    }
    .conv-item {
      text-align: left;
      width: 100%;
      background: #182232;
      border: 1px solid #263349;
      color: #e5e7eb;
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 13px;
      cursor: pointer;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .conv-item:hover { background: #202d42; }
    .conv-item.active {
      background: #2563eb;
      border-color: #3b82f6;
      color: #ffffff;
      font-weight: 600;
    }
    .chat-panel { display: flex; flex-direction: column; }
    .chat-box {
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 16px;
      padding: 18px;
      height: 60vh;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .msg-row { display: flex; align-items: flex-start;
