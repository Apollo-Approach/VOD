#!/bin/bash
BASE_DIR="${BASE_DIR:-/home/user}"
cd "${BASE_DIR}"/VOD || exit 1
sudo nohup "${BASE_DIR}"/venv/bin/python3 -m uvicorn api_server:app --host 0.0.0.0 --port 6050 > /tmp/api_server_6050.log 2>&1 &
sudo nohup "${BASE_DIR}"/venv/bin/python3 -m uvicorn api_server:app --host 0.0.0.0 --port 8000 > /tmp/api_server_8000.log 2>&1 &
