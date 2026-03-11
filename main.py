import argparse
import subprocess
import sys
import os

def run_ingest():
    print("[SYSTEM] Uruchamianie pobierania danych (NASA TAP & KIDA setup)...")
    subprocess.run([sys.executable, "scripts/data_ingest.py"])

def run_training():
    print("[SYSTEM] Rozpoczęcie treningu GE-GNN (Optymalizacja termodynamiczna)...")
    subprocess.run([sys.executable, "scripts/train.py"])

def run_backend_test():
    print("[SYSTEM] Testowanie silnika GE-GNN i Guardrails...")
    subprocess.run([sys.executable, "scripts/anomaly_detector.py"])

def run_dashboard():
    print("[SYSTEM] Inicjalizacja SpaceX Dashboard (Streamlit)...")
    dashboard_path = os.path.join("scripts", "dashboard.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", dashboard_path])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HACK-4-SAGE: Digital Twin Orchestrator")
    parser.add_argument('--ingest', action='store_true', help="Pobierz dane z NASA i przygotuj KIDA")
    parser.add_argument('--train', action='store_true', help="Wytrenuj model AI na prawach termodynamiki")
    parser.add_argument('--test', action='store_true', help="Uruchom test detekcji anomalii w terminalu")
    parser.add_argument('--ui', action='store_true', help="Uruchom interfejs wizualny SpaceX")
    
    args = parser.parse_args()
    
    if args.ingest:
        run_ingest()
    elif args.train:
        run_training()
    elif args.test:
        run_backend_test()
    elif args.ui:
        run_dashboard()
    else:
        print("Brak argumentów. Użycie: python main.py [--ingest | --train | --test | --ui]")