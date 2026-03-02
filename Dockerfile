# FinFlock Quant – Financial Data Extraction & Analysis
FROM python:3.11-slim

WORKDIR /app

# Render injects PORT at runtime; default for local Docker
ENV PORT=8501

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app.py .
COPY .streamlit/ .streamlit/

EXPOSE 8501

# Use PORT so Render can route traffic (Render sets PORT, e.g. 10000)
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
