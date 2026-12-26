#!/bin/sh
uvicorn api:app --host 127.0.0.1 --port 8000 &
exec streamlit run ui.py --server.address 0.0.0.0 --server.port 7860