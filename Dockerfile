FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY docs ./docs

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

CMD ["python3", "-m", "pulsedata.cli", "--rows", "500000", "--output", "artifacts"]
