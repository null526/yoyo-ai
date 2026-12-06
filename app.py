import os
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

app = Flask(__name__)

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


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    incoming_history = data.get("history") or []

    if not user_message:
        return jsonify({"reply": "Te rog să îmi scrii un mesaj ca să îți pot răspunde."})

    if not os.environ.get("GROQ_API_KEY"):
        return jsonify({
            "reply": "Acum îmi pregătesc conexiunea și revin imediat. Te rog să mai încerci o dată într-un minut."
        })

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if isinstance(incoming_history, list):
        for item in incoming_history[-20:]:
            if isinstance(item, dict):
                role = item.get("role")
                content = item.get("content")
                if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": content})

    if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != user_message:
        messages.append({"role": "user", "content": user_message})

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.8,
            max_completion_tokens=8192,
        )
        reply_text = (completion.choices[0].message.content or "").strip()
        if not reply_text:
            reply_text = "Am notat ce ai spus. Hai să detaliem împreună."
        return jsonify({"reply": reply_text})
    except Exception:
        return jsonify({
            "reply": "Am întâmpinat o mică întrerupere temporară. Mai trimite o dată mesajul și continuăm imediat."
        })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
