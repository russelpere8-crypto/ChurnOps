FROM python:3.15-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pandas==3.1.2 numpy==2.5.5 scikit-learn==1.10.0 joblib

COPY src/ ./src/
COPY artifacts/logistic_regression_final.joblib ./artifacts/
COPY artifacts/model_selection.json ./artifacts/

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
