FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg
WORKDIR /project
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m demo && chown demo:demo /project
COPY *.py ./
USER demo
RUN python fetch_weights.py && python -m unittest -q
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
