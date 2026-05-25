FROM python:3.12-slim

ENV MPLCONFIGDIR=/tmp/matplotlib-gf-screening
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "example_run.py"]
