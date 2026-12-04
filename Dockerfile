FROM python:3.13.7-slim-bookworm
ENV PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY tests ./tests
CMD ["python", "-m", "src.cli", "--full"]