FROM python:3.11-slim AS cloner

RUN apt-get update && apt-get install -y git --no-install-recommends && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone https://github.com/Bclound/searCrawl.git .

FROM python:3.11-slim

WORKDIR /app

COPY --from=cloner /app/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

RUN playwright install --with-deps

COPY --from=cloner /app .

EXPOSE 3000

CMD ["python", "main.py"]
