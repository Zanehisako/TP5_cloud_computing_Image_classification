FROM python:3.9

WORKDIR /code

# Copy requirements and install
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy the app code
COPY ./main.py /code/

# Create a writable directory for cache/downloads
RUN mkdir -p /code/cache && chmod 777 /code/cache
ENV TORCH_HOME=/code/cache

# Start the app using FastAPI CLI
# We explicitly set the port to 7860 for Hugging Face
CMD ["fastapi", "run", "main.py", "--port", "7860"]