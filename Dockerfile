FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EVAL_MINER_DATA=/data
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY eval_miner ./eval_miner
COPY .streamlit ./.streamlit
RUN useradd --create-home --uid 10001 app && mkdir -p /data /logs && chown app /data /logs
USER app
EXPOSE 8077 8501
CMD ["python", "-m", "eval_miner", "serve", "--host", "0.0.0.0"]
