FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg HF_HOME=/cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-week3.txt requirements-week4.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install --no-cache-dir -r requirements.txt -r requirements-week3.txt -r requirements-week4.txt
COPY waferguard ./waferguard
COPY configs ./configs
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=8s --start-period=180s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1
CMD ["python","-m","uvicorn","waferguard.service.api:app","--host","0.0.0.0","--port","8000","--workers","1"]
