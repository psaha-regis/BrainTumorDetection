FROM python:3.11-slim

# Links this image to the GitHub repo (gives the repo access to the package)
LABEL org.opencontainers.image.source=https://github.com/psaha-regis/BrainTumorDetection

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY unet_brain_mri.keras .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
