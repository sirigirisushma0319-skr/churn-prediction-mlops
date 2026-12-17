FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src

COPY pyproject.toml ./
RUN pip install --no-cache-dir numpy pandas scikit-learn scipy joblib matplotlib fastapi "uvicorn[standard]"

COPY src ./src

# Train inside the image so the model matches the installed library versions.
RUN python -m churn.train --n-samples 6000

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "churn.api:app", "--host", "0.0.0.0", "--port", "8000"]
