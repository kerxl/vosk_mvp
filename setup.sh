#!/bin/bash
# Установка и запуск Vosk Voice Chat MVP

set -e

echo "🔧 Vosk Voice Chat MVP — Установка"
echo "===================================="

# Проверяем Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 не установлен"
    exit 1
fi
echo "✅ Python: $(python3 --version)"

# Проверяем ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "❌ ffmpeg не установлен. Установите: sudo apt install ffmpeg"
    exit 1
fi
echo "✅ ffmpeg: $(ffmpeg -version | head -1)"

# Проверяем Ollama
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "⚠️  Ollama не запущена! Запустите: ollama serve"
    exit 1
fi
echo "✅ Ollama: доступна"

# Создаём виртуальное окружение
if [ ! -d "venv" ]; then
    echo ""
    echo "📦 Создаю виртуальное окружение..."
    python3 -m venv venv
fi

# Устанавливаем зависимости
echo "📦 Устанавливаю зависимости..."
./venv/bin/pip install -r requirements.txt -q

echo ""
echo "✅ Установка завершена!"
echo ""
echo "🚀 Запуск:"
echo "    ./venv/bin/python main.py"
echo ""
echo "Затем откройте http://localhost:8080 в браузере"
