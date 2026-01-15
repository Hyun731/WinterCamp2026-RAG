FROM python:3.12

WORKDIR /app

COPY requirements.txt .

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY . .

EXPOSE 7777

ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port","7777"]