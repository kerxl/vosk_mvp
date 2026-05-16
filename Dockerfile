FROM python:3.12-slim

# Системные зависимости
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python-зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Код приложения
COPY main.py .
COPY static/ static/

# Скачиваем модель Vosk при сборке образа
RUN python -c "\
from pathlib import Path; \
import urllib.request, zipfile; \
MODEL_DIR = Path('model'); \
MODEL_DIR.mkdir(exist_ok=True); \
print('⬇️  Скачиваю модель Vosk (≈50 MB)...'); \
urllib.request.urlretrieve('https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip', 'model/model.zip'); \
print('📦 Распаковываю...'); \
zipfile.ZipFile('model/model.zip', 'r').extractall('model'); \
Path('model/model.zip').unlink(); \
print('✅ Модель Vosk готова')"

EXPOSE 8080

ENV OLLAMA_URL=http://ollama:11434/api/chat

CMD ["python", "main.py"]