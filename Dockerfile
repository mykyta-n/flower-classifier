FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-runtime.txt
COPY conf/config.yaml conf/
COPY app.py flower_data.py ./
COPY templates/index.html templates/
COPY models/flower.keras models/classes.json models/
COPY data/flower_photos/ data/flower_photos/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --start-period=60s --interval=15s --timeout=5s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=3)"
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port \"$PORT\""]
