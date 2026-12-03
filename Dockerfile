FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Shell form so ${PORT} expands (Cloud Run sets it); exec keeps uvicorn as PID 1.
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}
