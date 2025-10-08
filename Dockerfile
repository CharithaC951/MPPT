# 1. Base Image: Use a robust Python base image
FROM python:3.10-slim

# 2. Install system dependencies required for OpenCV
# CRITICAL for CV2 and MediaPipe to work on Linux
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        libsm6 \
        libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 3. Set working directory inside the container
WORKDIR /app

# 4. Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the application code (now two files)
COPY app.py .
COPY pickupNickel.py .

# 6. Define the command to run the service
# The app.py file is the entry point for the Flask application
CMD ["python", "app.py"]