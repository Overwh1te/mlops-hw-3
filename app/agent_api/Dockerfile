FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY app/agent_api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://pytorch.org -r /app/requirements.txt

COPY app /app/app
COPY scripts /app/scripts
COPY tests /app/tests

CMD ["uvicorn", "app.agent_api.main:app", "--host", "0.0.0.0", "--port", "8080"]
