#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

LOG_DIR="/tmp/analisis_plantas"
mkdir -p "$LOG_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "Se requiere uv para ejecutar el proyecto (https://docs.astral.sh/uv/)." >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "Se requiere curl para verificar que el backend esté listo." >&2
  exit 1
fi

# Reutiliza un entorno virtual existente (p. ej. el de la carpeta superior "Image").
# No se crea uno nuevo; define VENV_DIR para forzar una ruta concreta.
VENV_DIR="${VENV_DIR:-}"
if [[ -z "$VENV_DIR" ]]; then
  search_dir="$ROOT_DIR"
  while [[ "$search_dir" != "/" ]]; do
    if [[ -x "$search_dir/.venv/bin/python" ]]; then
      VENV_DIR="$search_dir/.venv"
      break
    fi
    search_dir="$(dirname "$search_dir")"
  done
fi

if [[ -z "$VENV_DIR" || ! -x "$VENV_DIR/bin/python" ]]; then
  echo "No se encontró un entorno virtual (.venv) existente; este script no crea uno nuevo." >&2
  echo "Crea el entorno con 'uv venv' o define VENV_DIR=/ruta/al/.venv." >&2
  exit 1
fi

echo "Usando entorno virtual existente: $VENV_DIR"

if ! "$VENV_DIR/bin/python" -c "import importlib.util as u, sys, importlib.metadata as m; mods=['fastapi','uvicorn','sklearn','joblib','skimage','tensorflow','flask','multipart']; ok=all(u.find_spec(x) for x in mods); ok=ok and m.version('scikit-learn')=='1.6.1'; sys.exit(0 if ok else 1)"; then
  echo "Instalando dependencias faltantes o ajustando versiones con uv en $VENV_DIR ..."
  uv pip install --python "$VENV_DIR/bin/python" -r "$ROOT_DIR/requirements.txt" --quiet
fi

UV_RUN=(uv run --no-project --python "$VENV_DIR/bin/python")

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Iniciando backend FastAPI en http://127.0.0.1:8000 ..."
"${UV_RUN[@]}" python -m uvicorn backend:app --host 127.0.0.1 --port 8000 \
  >"$LOG_DIR/backend.log" 2>&1 &
BACKEND_PID=$!

for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "El backend terminó antes de estar listo. Revisa $LOG_DIR/backend.log" >&2
    tail -n 40 "$LOG_DIR/backend.log" >&2 || true
    exit 1
  fi
  sleep 1
done

if ! curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
  echo "El backend no respondió a tiempo. Revisa $LOG_DIR/backend.log" >&2
  exit 1
fi

echo "Iniciando frontend Flask en http://127.0.0.1:5000 ..."
"${UV_RUN[@]}" python app.py >"$LOG_DIR/frontend.log" 2>&1 &
FRONTEND_PID=$!

for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:5000/ >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "El frontend terminó antes de estar listo. Revisa $LOG_DIR/frontend.log" >&2
    tail -n 40 "$LOG_DIR/frontend.log" >&2 || true
    exit 1
  fi
  sleep 1
done

echo
echo "Abre http://127.0.0.1:5000"
echo "Logs: $LOG_DIR/backend.log y $LOG_DIR/frontend.log"
echo "Presiona Ctrl+C para detener ambos servicios."

wait "$FRONTEND_PID"
