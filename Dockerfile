FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src
COPY data data
# Training takes seconds, so the model is built into the image.
RUN python src/main.py train
EXPOSE 8000
CMD ["uvicorn", "intent_router.serve:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
