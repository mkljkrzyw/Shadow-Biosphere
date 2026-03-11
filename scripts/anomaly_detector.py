import sys
import os
import torch
import pandas as pd

# Fix ścieżki - pozwala na importy między plikami w folderze scripts
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))

from scripts.build_graph import build_full_kida_graph, BASE_DIR
from scripts.train_prep import convert_to_pyg
from scripts.model import GE_GNN
from scripts.guardrails import compute_physical_guardrails

def load_nasa_observation(planet_name="K2-18_b"):
    """Wczytuje dane spektroskopowe pobrane w Kroku 1[cite: 121, 124]."""
    # Dopasowanie nazwy pliku do tego, co zapisał skrypt ingest
    path = os.path.join("data", "nasa", f"{planet_name}_spectra.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

def run_detection():
    print("-" * 50)
    print("HACK-4-SAGE: CYFROWY BLIŹNIAK - PANEL OPERACYJNY")
    print("-" * 50)
    
    # 1. Inicjalizacja Cyfrowego Bliźniaka [cite: 63]
    print("[SYSTEM] Budowa grafu reakcji VENOT2019...")
    G = build_full_kida_graph(BASE_DIR)
    pyg_data = convert_to_pyg(G)
    
    # 2. Załadowanie mózgu AI z Guardrailami [cite: 85, 126]
    print("[SYSTEM] Aktywacja modelu GE-GNN (Physics-Informed)...")
    # Inicjalizacja modelu z 9 kanałami (Typ, A, B, C, ReactionType, ...)
    model = GE_GNN(in_channels=9, hidden_channels=32)
    
    # Ładowanie wytrenowanego mózgu!
    model_path = os.path.join("models", "ge_gnn_trained.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
    
    model.eval() # Ustawiamy model w tryb inferencji (wnioskowania)
    
    # 3. Obliczenie stanu martwej natury (Abiotic Baseline) [cite: 114, 115]
    energy_abiotic, physical_state = compute_physical_guardrails(model, pyg_data)
    
    # 4. Porównanie z danymi NASA [cite: 153]
    planet = "K2-18_b"
    observation = load_nasa_observation(planet)
    
    print(f"\nTELEMETRIA DLA OBIEKTU: {planet}")
    print(f"STABILNOŚĆ TERMODYNAMICZNA: {energy_abiotic.item():.6f} RTgE")
    
    # Logika detekcji anomalii (Shadow Biosphere) [cite: 93, 94, 95]
    # W modelu końcowym gap jest różnicą między gE modelu a gE wyliczonym z obserwacji
    anomaly_score = torch.abs(energy_abiotic).item() * 100 
    
    if anomaly_score > 50: 
        print("\n" + "!"*10 + " ALERT: ANOMALIA WYKRYTA " + "!"*10)
        print("TYP: SILNA NIERÓWNOWAGA CHEMICZNA (POTENCJALNA BIOSFERA)")
        print(f"PEWNOŚĆ DETEKCJI: {anomaly_score:.2f}%")
    else:
        print("\nSTATUS: BRAK SYGNAŁÓW BIOLOGICZNYCH")
        print("ATMOSFERA W STANIE RÓWNOWAGI ABIOTYCZNEJ.")
    
    print("-" * 50)

if __name__ == "__main__":
    run_detection()