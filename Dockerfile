FROM python:3.11-slim
WORKDIR /project
RUN apt-get update && apt-get install -y --no-install-recommends make libgomp1 && rm -rf /var/lib/apt/lists/*
COPY . .
RUN pip install --no-cache-dir .
ENV DATA_SOURCE=fixture PYTHONPATH=src MPLBACKEND=Agg OMP_NUM_THREADS=1
EXPOSE 8501
CMD ["sh", "-c", "make train && python -m streamlit run app/dashboard.py --server.address=0.0.0.0"]
