FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY manus_api.py server.py ./
RUN useradd --create-home app
USER app
ENV PORT=8000
EXPOSE 8000
CMD ["python", "server.py"]
