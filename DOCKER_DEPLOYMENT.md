# HACK-4-SAGE: Docker Deployment Guide

## Overview

This project is fully dockerized and can be run with a single command. The setup includes:
- PyTorch 2.0.1 with CUDA 11.7
- PyTorch Geometric for graph neural networks
- Streamlit dashboard on port 8501
- All necessary dependencies for the GE-GNN model

## Prerequisites

1. **Docker** and **Docker Compose** installed
   - Windows: Docker Desktop
   - Linux: Docker Engine + Docker Compose plugin
   - macOS: Docker Desktop

2. **GPU Support (Optional)**
   - NVIDIA GPU with drivers installed
   - NVIDIA Container Toolkit installed

## Quick Start

### Method 1: Using Docker Compose (Recommended)

```bash
# Build and start the application
docker-compose up --build

# Or in detached mode
docker-compose up --build -d

# Stop the application
docker-compose down
```

The dashboard will be available at: **http://localhost:8501**

### Method 2: Using Docker Directly

```bash
# Build the Docker image
docker build -t hack4sage-shadow-biosphere-twin .

# Run the container
docker run -p 8501:8501 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  hack4sage-shadow-biosphere-twin
```

## Project Structure in Docker

```
/app
├── main.py              # Main orchestrator
├── scripts/             # All Python scripts
├── data/                # Mounted volume for data
├── models/              # Mounted volume for trained models
├── requirements.txt     # Python dependencies
└── environment.yml      # Conda environment (optional)
```

## Available Commands

The container supports multiple modes of operation:

### 1. Dashboard Mode (Default)
```bash
# Runs the Streamlit dashboard
docker-compose up
# or
docker run ... hack4sage-shadow-biosphere-twin
```

### 2. Data Ingestion Mode
```bash
# Download NASA and KIDA data
docker run ... hack4sage-shadow-biosphere-twin python main.py --ingest
```

### 3. Training Mode
```bash
# Train the GE-GNN model
docker run ... hack4sage-shadow-biosphere-twin python main.py --train
```

### 4. Testing Mode
```bash
# Run anomaly detection tests
docker run ... hack4sage-shadow-biosphere-twin python main.py --test
```

## Environment Configuration

### Docker Compose Environment Variables

The following environment variables are set in `docker-compose.yml`:
- `PYTHONUNBUFFERED=1`: Immediate Python output
- `PYTHONPATH=/app`: Python module path
- `STREAMLIT_SERVER_PORT=8501`: Dashboard port
- `STREAMLIT_SERVER_ADDRESS=0.0.0.0`: Listen on all interfaces
- `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`: Disable usage statistics

### GPU Support

To enable GPU support, uncomment the GPU section in `docker-compose.yml`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

Then run:
```bash
docker-compose up --build
```

## Data Persistence

The following directories are mounted as volumes:
- `./data` → `/app/data`: NASA and KIDA datasets
- `./models` → `/app/models`: Trained model weights
- `./logs` → `/app/logs`: Application logs (optional)

**Important**: Data in these directories persists between container restarts.

## Health Check

The container includes a health check that runs every 30 seconds:
```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import sys; sys.exit(0)" || exit 1
```

## Troubleshooting

### 1. Port Already in Use
```bash
# Change the port mapping in docker-compose.yml
ports:
  - "8502:8501"  # Map host port 8502 to container port 8501
```

### 2. Docker Build Fails
- Check internet connection
- Ensure Docker has enough resources (4GB RAM minimum)
- Try building without cache: `docker-compose build --no-cache`

### 3. GPU Not Detected
- Verify NVIDIA drivers are installed: `nvidia-smi`
- Install NVIDIA Container Toolkit
- Check Docker GPU support: `docker run --rm --gpus all nvidia/cuda:11.7-base nvidia-smi`

### 4. Permission Issues (Linux/macOS)
```bash
# Fix permission for mounted volumes
sudo chmod -R 777 data/ models/
```

## Validation

To validate the Docker setup, run:
```bash
python test_docker_setup.py
```

This script checks:
- All required files exist
- Dockerfile has correct instructions
- Requirements.txt contains key packages
- Directory structure is correct

## Development with Conda (Optional)

If you prefer to develop outside Docker, use the Conda environment:

```bash
# Create environment from environment.yml
conda env create -f environment.yml

# Activate environment
conda activate hack4sage

# Run the application
python main.py --ui
```

## Cleaning Up

```bash
# Stop and remove containers
docker-compose down

# Remove Docker images
docker rmi hack4sage-shadow-biosphere-twin

# Remove unused Docker resources
docker system prune -a
```

## Support

For issues with Docker deployment:
1. Check the troubleshooting section above
2. Verify Docker is running: `docker version`
3. Check container logs: `docker-compose logs`
4. Test Docker with a simple image: `docker run hello-world`