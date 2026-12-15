from __future__ import annotations

import asyncio
import json
import logging
import threading
from base64 import b64encode
from contextlib import asynccontextmanager
from importlib import import_module
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
ENLACES_PATH = BASE_DIR / "data" / "enlaces_enfermedad.json"

MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
VIEW_SIZE = (256, 256)
UMBRAL_FIJO = 0.5
COLORS_BGR = [(188, 130, 77), (250, 218, 196), (135, 81, 0)]

logger = logging.getLogger("analisis_plantas.backend")

_pipeline = None
_enlaces = None
_inference_lock = threading.Lock()


def cargar_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = import_module("5_pipeline_inferencia")
    return _pipeline


def cargar_enlaces() -> dict:
    global _enlaces
    if _enlaces is None:
        try:
            _enlaces = json.loads(ENLACES_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.warning("No se pudieron cargar los enlaces curados: %s", error)
            _enlaces = {}
    return _enlaces


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.modelos_listos = False
    app.state.error_modelos = None
    try:
        pipeline = cargar_pipeline()
        pipeline.cargar_artefactos()
        app.state.modelos_listos = True
    except Exception as error:
        app.state.error_modelos = str(error)
        logger.exception("Modelos no disponibles al iniciar")
    yield


app = FastAPI(title="Análisis de salud de plantas", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def error_json(message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def decode_image(payload: bytes) -> np.ndarray:
    with Image.open(BytesIO(payload), formats=sorted(IMAGE_FORMATS)) as header:
        if header.width * header.height > MAX_PIXELS:
            raise ValueError("La imagen supera los 24 megapíxeles.")

    img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo leer la imagen. Usa un archivo JPG, PNG o WebP válido.")
    return img


def png_data_url(img: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("No se pudo generar la vista del análisis.")
    return "data:image/png;base64," + b64encode(encoded.tobytes()).decode("ascii")


def highlight_instances(
    img: np.ndarray,
    labels: np.ndarray,
    instances: list[dict],
    mask: np.ndarray | None,
) -> np.ndarray:
    preview = img.copy()
    drawn = False
    for index, instance in enumerate(instances):
        if instance["label_watershed"] <= 1:
            continue
        region = labels == instance["label_watershed"]
        if not region.any():
            continue
        color = COLORS_BGR[index % len(COLORS_BGR)]
        preview[region] = np.rint(
            img[region] * 0.64 + np.array(color) * 0.36
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            region.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(preview, contours, -1, (255, 255, 255), 1)
        drawn = True

    if not drawn and mask is not None:
        contours, _ = cv2.findContours(
            (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(preview, contours, -1, (255, 255, 255), 1)

    return preview


def info_enfermedad(enfermedad: str) -> dict:
    info = cargar_enlaces().get(enfermedad, {})
    return {
        "url": info.get("url"),
        "fuente": info.get("fuente"),
        "idioma": info.get("idioma"),
    }


def analizar_imagen(img: np.ndarray) -> dict:
    pipeline = cargar_pipeline()
    with _inference_lock:
        resultado = pipeline.predecir_array(img, factor_dist=UMBRAL_FIJO)

    vista_original = cv2.resize(img, VIEW_SIZE, interpolation=cv2.INTER_AREA)
    instancias = resultado["instancias"]
    vistas = {
        "original": png_data_url(vista_original),
        "mascara": png_data_url(resultado["mascara"]),
        "segmentacion": png_data_url(
            highlight_instances(
                vista_original,
                resultado["etiquetas"],
                instancias,
                resultado["mascara"],
            )
        ),
    }

    return {
        "especie": resultado["especie"],
        "probabilidades_especie": resultado["probabilidades_especie"],
        "enfermedad": resultado["enfermedad"],
        "probabilidades_enfermedad": resultado["probabilidades_enfermedad"],
        "especie_usada_para_enfermedad": resultado["especie_usada_para_enfermedad"],
        "num_instancias": len(instancias),
        "cobertura": 100 * resultado["cobertura"],
        "umbral": UMBRAL_FIJO,
        "instancias": instancias,
        "vistas": vistas,
        "info_enfermedad": info_enfermedad(resultado["enfermedad"]),
    }


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {
        "estado": "ok" if app.state.modelos_listos else "degradado",
        "modelos_listos": app.state.modelos_listos,
        "error_modelos": None if app.state.modelos_listos else app.state.error_modelos,
    }


@app.post("/api/analizar")
async def analizar(
    imagen: UploadFile = File(...),
    factor: str = Form("0.5"),
):
    if factor not in {"0.5", "0.50"}:
        return error_json(
            "El umbral de segmentación está fijo en 0.50 porque fue el valor usado en el entrenamiento.",
            400,
        )

    if not app.state.modelos_listos:
        return error_json(
            "No se pudieron cargar los modelos de inferencia. Revisa /api/health o el log del backend.",
            503,
        )

    payload = await imagen.read(MAX_UPLOAD + 1)
    if len(payload) > MAX_UPLOAD:
        return error_json("La imagen supera el límite de 8 MB.", 413)

    try:
        img = decode_image(payload)
    except Image.DecompressionBombError:
        return error_json("La imagen supera los 24 megapíxeles.", 422)
    except ValueError as error:
        return error_json(str(error), 422)
    except (OSError, cv2.error):
        return error_json(
            "No se pudo leer la imagen. Usa un archivo JPG, PNG o WebP válido.",
            422,
        )

    try:
        resultado = await asyncio.to_thread(analizar_imagen, img)
    except Exception:
        logger.exception("Falló la inferencia de la imagen")
        return error_json("No se pudo completar el análisis de la imagen.", 500)

    return resultado


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend:app", host="127.0.0.1", port=8000)
