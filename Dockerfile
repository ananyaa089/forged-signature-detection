FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# checkpoints/ and static/uploads/ are expected to exist even if empty
RUN mkdir -p checkpoints static/uploads

ENV FLASK_DEBUG=0
EXPOSE 5000

CMD ["python", "app.py"]
