#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

LOG_DIR="/tmp/analisis_plantas"
mkdir -p "$LOG_DIR"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
elif [[ -x "$ROOT_DIR/venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "Se requiere curl para verificar que el backend esté listo." >&2
  exit 1
fi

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
"$PYTHON_BIN" -m uvicorn backend:app --host 127.0.0.1 --port 8000 \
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
"$PYTHON_BIN" app.py >"$LOG_DIR/frontend.log" 2>&1 &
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
