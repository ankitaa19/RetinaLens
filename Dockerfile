FROM python:3.12-slim
WORKDIR /app
COPY requirements-runtime-base.txt constraints.txt ./
COPY scripts/install_cpu_runtime.sh scripts/install_cpu_runtime.sh
RUN sh scripts/install_cpu_runtime.sh
COPY retinaiq retinaiq
COPY backend backend
COPY docs docs
CMD ["sh", "-c", "python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
