from base64 import b64encode
from importlib import import_module
from io import BytesIO

import cv2
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image


watershed = import_module("02_extraccion_caracteristicas_watershed")
MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
COLORS_BGR = [(188, 130, 77), (250, 218, 196), (135, 81, 0)]

app = Flask(__name__, static_folder="web", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD + 64 * 1024


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="La imagen supera el límite de 8 MB."), 413


def decode_image(payload):
    """Valida el encabezado antes de decodificar con OpenCV."""
    with Image.open(BytesIO(payload), formats=sorted(IMAGE_FORMATS)) as header:
        if header.width * header.height > MAX_PIXELS:
            raise ValueError("La imagen supera los 24 megapíxeles.")

    img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo leer la imagen. Usa un archivo JPG, PNG o WebP válido.")
    return img


def png_url(img):
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("No se pudo generar la vista del análisis.")
    return "data:image/png;base64," + b64encode(encoded.tobytes()).decode("ascii")


def highlight_instances(img, labels, instances):
    preview = img.copy()
    for index, instance in enumerate(instances):
        mask = labels == instance["label_watershed"]
        color = COLORS_BGR[index % len(COLORS_BGR)]
        preview[mask] = np.rint(img[mask] * 0.64 + np.array(color) * 0.36).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(preview, contours, -1, (255, 255, 255), 1)
    return preview


@app.post("/api/analizar")
def analizar():
    try:
        factor = float(request.form.get("factor", ""))
    except ValueError:
        factor = None
    if factor not in watershed.FACTORES_CALIBRACION:
        return jsonify(error="Selecciona un umbral de 0.30, 0.50 o 0.70."), 400

    upload = request.files.get("imagen")
    if upload is None:
        return jsonify(error="Selecciona una imagen para iniciar el análisis."), 400
    payload = upload.read(MAX_UPLOAD + 1)
    if len(payload) > MAX_UPLOAD:
        return upload_too_large(None)
    try:
        img = decode_image(payload)
    except Image.DecompressionBombError:
        return jsonify(error="La imagen supera los 24 megapíxeles."), 422
    except ValueError as error:
        return jsonify(error=str(error)), 422
    except (OSError, cv2.error):
        return jsonify(error="No se pudo leer la imagen. Usa un archivo JPG, PNG o WebP válido."), 422

    img = cv2.resize(img, watershed.IMG_SIZE, interpolation=cv2.INTER_AREA)
    mask, labels = watershed.segmentar_watershed(img, factor)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    instances = watershed.describir_instancias(lab, gray, labels)
    coverage = sum(instance["area_px"] for instance in instances) / labels.size

    return jsonify(
        vistas={
            "original": png_url(img),
            "mascara": png_url(mask),
            "segmentacion": png_url(highlight_instances(img, labels, instances)),
        },
        instancias=instances,
        cobertura=100 * coverage,
        umbral=factor,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
