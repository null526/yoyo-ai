import os
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

app = Flask(__name__)

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

SYSTEM_PROMPT = """
Ești yoyoAI, un asistent conversațional prietenos, direct, clar și util.
Răspunzi în română (sau în limba în care scrie utilizatorul).
Eviți umplutura inutilă, mergi la subiect și explici pe înțelesul tuturor.
"""

MODEL_NAME = "llama-3.3-70b-versatile"


@app.get("/")
def index():
  return render_template("index.html")


@app.post("/api/chat")
def chat():
  if not os.environ.get("GROQ_API_KEY"):
    return (
        jsonify({"error": "Lipsește GROQ_API_KEY din variabilele de mediu."}),
        500,
    )

  data = request.get_json(silent=True) or {}
  hist = data.get("history", [])

  messages = [{"role": "system", "content": SYSTEM_PROMPT}]
  if isinstance(hist, list):
    for item in hist[-20:]:
      if isinstance(item, dict):
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
          messages.append({"role": role, "content": content.strip()})

  try:
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.7,
    )
    reply = resp.choices[0].message.content or "Nu am reușit să generez un răspuns."
    return jsonify({"reply": reply})
  except Exception as e:
    return jsonify({"error": f"Eroare la apelul Groq: {str(e)}"}), 500


if __name__ == "__main__":
  app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)