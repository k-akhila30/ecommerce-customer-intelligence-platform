FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY data/processed ./data/processed
COPY models ./models

RUN pip install --no-cache-dir .

EXPOSE 8000 8501
# Default: API. Override for the dashboard, e.g.
#   docker run -p 8501:8501 <image> streamlit run app/streamlit_app.py --server.address 0.0.0.0
CMD ["uvicorn", "customer_intelligence.api:app", "--host", "0.0.0.0", "--port", "8000"]
