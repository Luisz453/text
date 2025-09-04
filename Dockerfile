FROM python:3.7-slim


RUN apt-get update && \
    apt-get install -y git wget && \
    apt-get clean


WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

RUN python3 -c "import gpt_2_simple as gpt2; gpt2.download_gpt2(model_name='124M')"

EXPOSE 5000

CMD ["python3", "app.py"]

