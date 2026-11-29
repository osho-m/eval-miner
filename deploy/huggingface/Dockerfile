# Hugging Face Space image: the Streamlit dashboard over a freshly simulated 14-day demo dataset.
# The demo data is built into the image, so every Space restart resets it (reviews included).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EVAL_MINER_DEMO=1
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY eval_miner ./eval_miner
COPY .streamlit ./.streamlit
# Simulated reviewers stop after day 7, so the public review queue has a real backlog to work through.
RUN python -m eval_miner --data-dir /app/demo simulate --reviewers-stop-day 7 && chown -R user /app/demo
USER user
ENV HOME=/home/user
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "eval_miner/dashboard.py", "--server.port", "7860", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--", "--data-dir", "/app/demo"]
