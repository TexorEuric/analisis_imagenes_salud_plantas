from os import environ

import requests
from flask import Flask, jsonify, request

BACKEND_URL = environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_UPLOAD = 8 * 1024 * 1024
TIMEOUT = (10, 180)

app = Flask(__name__, static_folder="web", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD + 64 * 1024


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="La imagen supera el límite de 8 MB."), 413


@app.get("/api/health")
def health():
    try:
        response = requests.get(f"{BACKEND_URL}/api/health", timeout=5)
    except requests.RequestException:
        return jsonify(error="El backend de análisis no está disponible."), 503
    return jsonify(response.json()), response.status_code


@app.post("/api/analizar")
def analizar():
    upload = request.files.get("imagen")
    if upload is None:
        return jsonify(error="Selecciona una imagen para iniciar el análisis."), 400

    payload = upload.read(MAX_UPLOAD + 1)
    if len(payload) > MAX_UPLOAD:
        return upload_too_large(None)

    archivos = {
        "imagen": (
            upload.filename or "imagen",
            payload,
            upload.mimetype or "application/octet-stream",
        )
    }
    datos = {"factor": request.form.get("factor", "0.5")}

    try:
        response = requests.post(
            f"{BACKEND_URL}/api/analizar",
            files=archivos,
            data=datos,
            timeout=TIMEOUT,
        )
    except requests.RequestException:
        return jsonify(error="No se pudo conectar al backend de análisis."), 503

    try:
        cuerpo = response.json()
    except ValueError:
        return jsonify(error="El backend devolvió una respuesta inválida."), 502

    return jsonify(cuerpo), response.status_code


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
