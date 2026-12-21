FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-research.txt ./
ARG INSTALL_TRANSFORMER=false
RUN if [ "$INSTALL_TRANSFORMER" = true ]; then pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-research.txt; else pip install --no-cache-dir -r requirements.txt; fi
COPY *.py ./
RUN useradd --create-home paperaudit && chown paperaudit /app
USER paperaudit
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
