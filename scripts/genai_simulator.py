import torch
import sys
import os

# Updated path handling
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from scripts.model import GE_GNN
from scripts.build_graph import build_full_kida_graph
from scripts.train_prep import convert_to_pyg
from scripts.guardrails import compute_physical_guardrails
from config import KIDA_VENOT_PATH, MODELS_DIR

# Alias for compatibility
BASE_DIR = KIDA_VENOT_PATH

def generate_shadow_biosphere(base_features, perturbation_scale=5.0):
    """
    GenAI: Generatywny model tworzący syntetyczne profile atmosferyczne.
    Wstrzykuje 'egzotyczny szum biologiczny' do abiotycznego tła.
    """
    # Używamy rozkładu normalnego do generowania syntetycznych stężeń
    noise = torch.randn_like(base_features) * perturbation_scale
    # Stężenia nie mogą być ujemne
    synthetic_features = base_features + torch.abs(noise) 
    return synthetic_features

def run_genai_simulation():
    print("-" * 50)
    print("HACK-4-SAGE: GenAI SHADOW BIOSPHERE SIMULATOR")
    print("-" * 50)
    
    G = build_full_kida_graph(BASE_DIR)
    pyg_data = convert_to_pyg(G)
    # Inicjalizacja modelu z 9 kanałami (Typ, A, B, C, ReactionType, ...)
    model = GE_GNN(in_channels=9, hidden_channels=32)
    
    # Ładowanie wytrenowanego mózgu!
    model_path = os.path.join(MODELS_DIR, "ge_gnn_trained.pth")
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            print("[SYSTEM] Model GenAI załadowany.")
        except Exception:
            print("[WARNING] Nie udało się załadować wag. Używam losowych wag.")
    
    model.eval() # Ustawiamy model w tryb inferencji (wnioskowania)
    
    # 1. Obliczenie czystego tła (Abiotic Baseline) z Guardrailami
    gE_abiotic, _ = compute_physical_guardrails(model, pyg_data)
    print(f"[BASELINE] Energia Gibbsa dla martwej planety: {gE_abiotic.item():.4f}\n")
    
    # 2. Generowanie 3 różnych syntetycznych scenariuszy egzotycznego życia
    for i in range(1, 4):
        scale = i * 2.5
        synthetic_x = generate_shadow_biosphere(pyg_data.x, perturbation_scale=scale)
        
        # Klonujemy graf i podmieniamy cechy węzłów na te wygenerowane przez GenAI
        pyg_data_synth = pyg_data.clone()
        pyg_data_synth.x = synthetic_x
        
        # Przepuszczamy syntetyczną atmosferę przez nasz fizyczny model GE-GNN
        gE_synth, _ = compute_physical_guardrails(model, pyg_data_synth)
        
        # Obliczamy deltę (Anomaly Score)
        gap = torch.abs(gE_synth - gE_abiotic).item() * 100
        
        print(f"=== SCENARIUSZ GenAI #{i} (Skala zaburzeń: {scale}) ===")
        print(f"Syntetyczna Energia Gibbsa: {gE_synth.item():.4f}")
        print(f"Nierównowaga termodynamiczna: {gap:.2f}%")
        
        if gap > 50:
            print("WYNIK: [KRYTYCZNA ANOMALIA] -> Shadow Biosphere potwierdzona.\n")
        else:
            print("WYNIK: Prawdopodobny szum abiotyczny (Abiotic noise).\n")

if __name__ == "__main__":
    run_genai_simulation()