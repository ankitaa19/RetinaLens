FROM python:3.12-slim
WORKDIR /app
COPY requirements-runtime.txt constraints.txt ./
RUN pip install --no-cache-dir -c constraints.txt torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -c constraints.txt -r requirements-runtime.txt
COPY retinaiq retinaiq
COPY backend backend
COPY docs docs
CMD ["sh", "-c", "python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
