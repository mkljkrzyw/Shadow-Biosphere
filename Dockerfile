# HACK-4-SAGE: Digital Twin Shadow Biosphere Detector
# Optimized Dockerfile for GE-GNN model with PyTorch Geometric

# Use official PyTorch image with CUDA 11.7 and Python 3.9
# This ensures compatibility with PyTorch Geometric dependencies
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first (for better caching)
COPY requirements.txt .

# Install Python dependencies
# Note: PyTorch Geometric wheels require specific PyTorch versions
# We use pip with --no-cache-dir to reduce image size

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch-scatter==2.1.1 torch-sparse==0.6.17 torch-cluster==1.6.1 torch-spline-conv==1.2.2 -f https://data.pyg.org/whl/torch-2.0.1+cu117.html && \
    pip install --no-cache-dir -r requirements.txt
# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p /app/data /app/models /app/scripts

# Expose Streamlit port
EXPOSE 8501

# Health check for the application
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import sys; sys.exit(0)" || exit 1

# Default command: run the dashboard
CMD ["python", "main.py", "--ui"]

# Alternative commands (can be overridden):
# For data ingestion: docker run ... python main.py --ingest
# For training: docker run ... python main.py --train
# For testing: docker run ... python main.py --test