FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (torch is already in the base image)
RUN pip install --no-cache-dir \
    flask \
    transformers \
    accelerate \
    xgboost \
    scikit-learn \
    numpy \
    math_verify \
    matplotlib \
    seaborn \
    tqdm

# Copy application code
COPY . /app

# Expose port
EXPOSE 8891

# Default command - override with docker-compose
CMD ["python", "server.py", "--help"]
