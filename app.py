"""
app.py

Flask backend for the semantic text compression web demo described in
Section III-D of "Meaning Matters" (Fig. 4). Exposes a single POST
endpoint, /compress, that runs the semantic compression pipeline on the
submitted text and returns the compressed text plus evaluation metrics
as JSON.

Run locally:
    python app.py

Then open http://127.0.0.1:5000/ in a browser.
"""

import os

from flask import Flask, jsonify, render_template, request

from src.semantic_compression import SemanticCompressor

app = Flask(__name__)

# The embedding + sentiment models are loaded once at startup so individual
# requests stay fast (loading DistilBERT/MiniLM per-request would be slow).
compressor = SemanticCompressor()

# Public demos: cap input size so one request cannot hog the CPU.
MAX_CHARS = 5000

# In production (gunicorn --preload) load the models once at startup.
if os.environ.get("WARM_UP_ON_IMPORT") == "1":
    compressor.warm_up()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compress", methods=["POST"])
def compress():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Please provide some text to compress."}), 400

    if len(text) > MAX_CHARS:
        return jsonify({"error": f"Text is too long. Please keep it under {MAX_CHARS} characters."}), 413

    try:
        result = compressor.compress(text)
    except Exception as exc:  # pragma: no cover - defensive guard for the demo UI
        return jsonify({"error": f"Compression failed: {exc}"}), 500

    return jsonify(result.to_dict())


if __name__ == "__main__":
    # Warm up the models once, before serving requests, so the first
    # request from the UI isn't stuck waiting on a cold model load.
    compressor.warm_up()
    # Bind to localhost only and keep the Werkzeug debugger off by default;
    # debug mode exposed on 0.0.0.0 would allow remote code execution.
    # Opt in with: FLASK_DEBUG=1 python app.py
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug)
