#!/usr/bin/env bash
# Start the web UI in the foreground. Usage: ./run.sh [port]   (default 8080)
cd "$(dirname "$0")" && exec .venv/bin/python -u server.py --host 0.0.0.0 --port "${1:-8080}"
