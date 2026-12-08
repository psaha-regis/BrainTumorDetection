FROM python:3.11-slim

# Links this image to the GitHub repo (gives the repo access to the package)
LABEL org.opencontainers.image.source=https://github.com/psaha-regis/BrainTumorDetection

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY display.py .

EXPOSE 8501

CMD ["streamlit", "run", "display.py", "--server.address=0.0.0.0", "--server.port=8501", "--theme.base=light", "--theme.primaryColor=#1d4ed8", "--server.maxUploadSize=20"]
