"""
Vosk Voice Chat MVP — голосовой чат с локальной LLM через Ollama.

Запуск:
    source venv/bin/activate
    python main.py
"""

import json
import os
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import httpx
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, StreamingResponse
from vosk import Model, KaldiRecognizer
import wave

# ─── Конфигурация ───────────────────────────────────────────────────────────

MODEL_DIR = Path("model")
VOSK_MODEL_URL = (
    "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip"
)
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"

# ─── Инициализация Vosk ─────────────────────────────────────────────────────


def download_vosk_model() -> Path:
    """Скачивает и распаковывает русскую модель Vosk, если её нет."""
    model_path = MODEL_DIR
    if model_path.exists() and any(model_path.iterdir()):
        # Модель уже есть — найдём папку внутри
        for child in model_path.iterdir():
            if child.is_dir() and (child / "am" / "final.mdl").exists():
                print(f"✅ Модель Vosk найдена: {child}")
                return child
        # Если структура плоская
        if (model_path / "am" / "final.mdl").exists():
            print(f"✅ Модель Vosk найдена: {model_path}")
            return model_path

    print("⬇️  Скачиваю модель Vosk (≈50 MB)...")
    model_path.mkdir(parents=True, exist_ok=True)
    zip_path = model_path / "model.zip"

    urllib.request.urlretrieve(VOSK_MODEL_URL, zip_path)

    print("📦 Распаковываю...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(model_path)

    zip_path.unlink()

    # Найдём распакованную папку
    for child in model_path.iterdir():
        if child.is_dir() and (child / "am" / "final.mdl").exists():
            print(f"✅ Модель распакована: {child}")
            return child

    raise RuntimeError("Не удалось найти распакованную модель Vosk")


# Загрузка модели при старте
model_path = download_vosk_model()
vosk_model = Model(str(model_path))
print("✅ Vosk модель загружена в память")


# ─── FastAPI приложение ─────────────────────────────────────────────────────

app = FastAPI(title="Vosk Voice Chat MVP")


@app.get("/")
async def index():
    """Отдаём главную страницу."""
    return FileResponse("static/index.html")


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """
    Принимает аудиофайл (webm/ogg/wav), конвертирует в WAV
    и распознаёт текст через Vosk.
    """
    # Сохраняем загруженный файл во временный файл
    suffix = Path(audio.filename or "audio.webm").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
        content = await audio.read()
        tmp_in.write(content)
        tmp_in_path = tmp_in.name

    # Конвертируем в WAV (16kHz, моно, 16-bit) через ffmpeg
    tmp_out_path = tmp_in_path + ".wav"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", tmp_in_path,
                "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
                tmp_out_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as e:
        return {"error": f"Ошибка конвертации аудио: {e}"}
    finally:
        os.unlink(tmp_in_path)

    # Распознаём через Vosk
    try:
        wf = wave.open(tmp_out_path, "rb")
        rec = KaldiRecognizer(vosk_model, wf.getframerate())
        rec.SetWords(True)

        results = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                partial = json.loads(rec.Result())
                if partial.get("text"):
                    results.append(partial["text"])

        # Финальный результат
        final = json.loads(rec.FinalResult())
        if final.get("text"):
            results.append(final["text"])

        wf.close()
    except Exception as e:
        return {"error": f"Ошибка распознавания: {e}"}
    finally:
        if os.path.exists(tmp_out_path):
            os.unlink(tmp_out_path)

    text = " ".join(results).strip()
    print(f"🎤 Распознано: {text}")
    return {"text": text}


@app.post("/api/chat")
async def chat(request: Request):
    """
    Потоковый чат с Ollama.
    Принимает список сообщений [{"role": "user", "content": "..."}, ...]
    Возвращает SSE-поток с токенами ответа.
    """
    try:
        messages = await request.json()
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse({"error": f"Неверный JSON: {e}"}, status_code=400)

    async def generate():
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST", OLLAMA_URL, json=payload
            ) as response:
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield f"data: {json.dumps({'content': content})}\n\n"
                        if chunk.get("done"):
                            yield "data: [DONE]\n\n"
                    except json.JSONDecodeError:
                        continue

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ─── Точка входа ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    print("\n🚀 Сервер запускается на http://localhost:8080\n")
    uvicorn.run(app, host="0.0.0.0", port=8080)
