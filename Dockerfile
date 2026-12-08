FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-mlops.txt ./
RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt shap==0.48.0 lime==0.2.0.1
COPY retinaiq retinaiq
COPY backend backend
COPY docs docs
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
