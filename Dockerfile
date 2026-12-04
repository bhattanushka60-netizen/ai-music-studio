FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fontconfig fonts-dejavu-core && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 10000

CMD ["gunicorn", "--workers", "1", "--threads", "2", "--max-requests", "30", "--max-requests-jitter", "5", "--timeout", "300", "--bind", "0.0.0.0:10000", "app:app"]
