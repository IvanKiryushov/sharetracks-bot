#!/bin/sh
# Собирает образ и (пере)запускает бота. Отдельный контейнер, портов наружу не открывает.
set -eu
cd "$(dirname "$0")"
if [ ! -f .env ]; then
  echo "Нет файла .env. Создайте его: cp .env.example .env && chmod 600 .env" >&2
  exit 1
fi
docker build -t sharetracks-bot .
docker rm -f sharetracks-bot >/dev/null 2>&1 || true
docker run -d --name sharetracks-bot --restart unless-stopped \
  --env-file .env -e DB_PATH=/data/sharetracks.db -e LISTEN_HOST=0.0.0.0 \
  -v sharetracks_data:/data --memory 128m --memory-swap 128m \
  --log-opt max-size=2m --log-opt max-file=2 \
  sharetracks-bot
