FROM python:3.11-slim

WORKDIR /app
COPY app/domain_api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app/domain_api /app/app/domain_api
CMD ["uvicorn", "app.domain_api.main:app", "--host", "0.0.0.0", "--port", "8001"]
