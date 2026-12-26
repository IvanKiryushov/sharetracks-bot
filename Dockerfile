FROM python:3.13-alpine
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sharetracks ./sharetracks
RUN adduser -D bot && mkdir /data && chown bot /data
USER bot
ENV PYTHONUNBUFFERED=1 DB_PATH=/data/sharetracks.db LISTEN_HOST=0.0.0.0
VOLUME /data
CMD ["python", "-m", "sharetracks"]
