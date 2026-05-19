# 1. Start with a lightweight official Python image
FROM python:3.10-slim

# 2. Prevent Python from writing .pyc files and force unbuffered logging for clean logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. Set up a secure working directory inside the container
WORKDIR /app

# 4. Install system dependencies required for image processing (OpenCV/PIL hooks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 5. Install optimized light versions of PyTorch (CPU-only), Flask, and Pillow sequentially
RUN pip install --no-cache-dir --upgrade pip

# We split these into separate runs so the server doesn't run out of RAM
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir Flask Pillow

# 6. Copy our model files and Python server script into the container work directory
COPY landscape_resnet50.pth /app/
COPY app.py /app/

# 7. Expose network port 5000 (the default port our Flask app listens on)
EXPOSE 5000

# 8. Define the execution command to launch our API when the container boots
CMD ["python", "app.py"]
