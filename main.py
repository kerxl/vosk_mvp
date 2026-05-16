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
import numpy as np
from fastapi import FastAPI, UploadFile, File, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from vosk import Model, KaldiRecognizer, SetLogLevel
import wave

# ─── Конфигурация ───────────────────────────────────────────────────────────

MODEL_DIR = Path("model")
VOSK_MODEL_URL = (
    "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip"
)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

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


@app.get("/style.css")
async def style():
    """Отдаём CSS."""
    return FileResponse("static/style.css", media_type="text/css")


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
        body = await request.json()
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse({"error": f"Неверный JSON: {e}"}, status_code=400)

    # Поддержка старого формата (список) и нового (объект с messages/temperature)
    if isinstance(body, list):
        messages = body
        temperature = 0.7
    else:
        messages = body.get("messages", [])
        temperature = body.get("temperature", 0.7)

    async def generate():
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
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


# ─── Wake Word Detection (WebSocket) ────────────────────────────────────────

WAKE_WORDS = ["джарвис", "жарвис", "ярвис"]  # варианты распознавания
SILENCE_THRESHOLD = 300      # RMS порог тишины
SILENCE_DURATION = 1.5       # секунд тишины = конец команды
SAMPLE_RATE = 16000


def audio_rms(audio_bytes: bytes) -> float:
    """Вычисляет RMS (громкость) аудио куска."""
    audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
    if len(audio_data) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_data.astype(np.float32) ** 2)))


def contains_wake_word(text: str) -> bool:
    """Проверяет, содержит ли текст wake word."""
    text_lower = text.lower().strip()
    return any(w in text_lower for w in WAKE_WORDS)


def remove_wake_word(text: str) -> str:
    """Удаляет wake word из текста команды."""
    text_lower = text.lower()
    for w in WAKE_WORDS:
        if w in text_lower:
            idx = text_lower.index(w)
            text = text[idx + len(w):].strip()
            break
    return text


@app.websocket("/ws/listen")
async def websocket_listen(websocket: WebSocket):
    """
    WebSocket для постоянного прослушивания с wake word детектором.

    Протокол:
    - Клиент шлёт PCM audio chunks (16kHz, mono, 16-bit)
    - Сервер шлёт JSON события:
      - {"event": "listening"} — слушаю wake word
      - {"event": "wake_word", "text": "..."} — обнаружен wake word
      - {"event": "partial", "text": "..."} — промежуточный результат команды
      - {"event": "command", "text": "..."} — финальная команда
    """
    await websocket.accept()
    print("🔌 WebSocket подключён")

    rec = KaldiRecognizer(vosk_model, SAMPLE_RATE)
    rec.SetWords(True)

    state = "listening"  # "listening" | "command"
    command_text = ""
    silence_chunks = 0
    silence_duration = SILENCE_DURATION  # можно менять через конфиг
    chunks_per_second = SAMPLE_RATE * 2 / 8000
    max_silence_chunks = int(silence_duration * chunks_per_second)

    try:
        await websocket.send_json({"event": "listening"})

        while True:
            data = await websocket.receive()

            # Поддержка текстовых конфиг-сообщений от клиента
            if "text" in data:
                try:
                    msg = json.loads(data["text"])
                    if msg.get("config") and "silence_duration" in msg["config"]:
                        silence_duration = float(msg["config"]["silence_duration"])
                        max_silence_chunks = int(silence_duration * chunks_per_second)
                        print(f"⚙️ Порог тишины: {silence_duration} сек")
                except (json.JSONDecodeError, ValueError):
                    pass
                continue

            if "bytes" not in data:
                continue
            data = data["bytes"]

            if len(data) == 0:
                continue

            # Обрабатываем аудио через Vosk
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                text = result.get("text", "").strip()
            else:
                partial = json.loads(rec.PartialResult())
                text = partial.get("partial", "").strip()

            if state == "listening":
                # Ищем wake word в результатах
                if text and contains_wake_word(text):
                    print(f"🔴 Wake word обнаружен: {text}")
                    state = "command"
                    command_text = remove_wake_word(text)
                    silence_chunks = 0
                    await websocket.send_json({
                        "event": "wake_word",
                        "text": text,
                    })
                    # Сбрасываем распознаватель для чистого захвата команды
                    rec = KaldiRecognizer(vosk_model, SAMPLE_RATE)
                    rec.SetWords(True)

            elif state == "command":
                # Захватываем команду
                rms = audio_rms(data)

                if text:
                    command_text = text
                    await websocket.send_json({
                        "event": "partial",
                        "text": text,
                    })
                    silence_chunks = 0

                if rms < SILENCE_THRESHOLD:
                    silence_chunks += 1
                else:
                    silence_chunks = 0

                # Тишина слишком долго → завершаем команду
                if silence_chunks >= max_silence_chunks and command_text:
                    print(f"✅ Команда: {command_text}")
                    await websocket.send_json({
                        "event": "command",
                        "text": command_text,
                    })
                    # Возвращаемся в режим ожидания wake word
                    state = "listening"
                    command_text = ""
                    silence_chunks = 0
                    rec = KaldiRecognizer(vosk_model, SAMPLE_RATE)
                    rec.SetWords(True)
                    await websocket.send_json({"event": "listening"})

    except WebSocketDisconnect:
        print("🔌 WebSocket отключён")
    except Exception as e:
        print(f"❌ WebSocket ошибка: {e}")


# ─── Точка входа ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    print("\n🚀 Сервер запускается на http://localhost:8080\n")
    uvicorn.run(app, host="0.0.0.0", port=8080)
