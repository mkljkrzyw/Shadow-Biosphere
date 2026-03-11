import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# NASA Config
NASA_DIR = os.path.join(DATA_DIR, "nasa")
NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# KIDA Config
KIDA_DIR = os.path.join(DATA_DIR, "kida")
KIDA_VENOT_PATH = os.path.join(KIDA_DIR, "VENOT2019")
KIDA_URL = "https://kida.astrochem-tools.org/download/VENOT2019.zip"
GRAPH_CACHE_PATH = os.path.join(KIDA_DIR, "kida_graph.pt")

# Training Config
TRAIN_EPOCHS = 40
TRAIN_BATCH_SIZE = 32
LEARNING_RATE = 0.005
MARGIN_LOSS = 5.0

# Ensure directories exist
os.makedirs(NASA_DIR, exist_ok=True)
os.makedirs(KIDA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
