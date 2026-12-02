FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (torch is already in the base image)
# Pin torchvision to match torch 2.6.0 from the base image; jinja2>=3.1.6 required by transformers chat templates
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
    tqdm \
    torchvision==0.21.0 \
    "jinja2>=3.1.6"

# Copy application code
COPY . /app

# Expose port
EXPOSE 8891

# Default command - override with docker-compose
CMD ["python", "server.py", "--help"]
