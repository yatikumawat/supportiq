FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only torch keeps the image small
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Train models at build time so the container is self-contained
RUN python -m supportiq.data.generate && python -m supportiq.ml.train && python -m supportiq.dl.train

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "supportiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
