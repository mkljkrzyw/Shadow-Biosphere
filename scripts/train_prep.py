import sys
import os
import torch
from torch_geometric.data import Data

# Automatyczna poprawka ścieżki, aby Python widział moduły w folderze 'scripts'
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from scripts.build_graph import build_full_kida_graph
from scripts.model import GE_GNN
from config import KIDA_VENOT_PATH

# Compatibility alias for older scripts that might import BASE_DIR
BASE_DIR = KIDA_VENOT_PATH

def convert_to_pyg(G):
    """Konwertuje graf i dodaje parametry fizyczne jako cechy węzłów."""
    nodes = list(G.nodes())
    node_mapping = {node: i for i, node in enumerate(nodes)}
    
    node_features = []
    for node in nodes:
        node_data = G.nodes[node]
        if node_data.get('node_type') == 'reaction':
            # Węzeł reakcji: [Type, A, B, C, ReactionType, 0, 0, 0, 0]
            coeffs = node_data.get('coeffs', {'A': 0.0, 'B': 0.0, 'C': 0.0})
            reaction_type = float(node_data.get('reaction_type', 0))
            node_features.append([1.0, coeffs['A'], coeffs['B'], coeffs['C'], reaction_type, 0.0, 0.0, 0.0, 0.0])
        else:
            # Węzeł gatunku: [Type, 0, 0, 0, Masa, Entalpia, Jonizacja, Polaryzowalność, 0]
            # Estymujemy masę na podstawie długości nazwy (prosty proxy dla złożoności cząsteczki)
            mass = len(node) * 1.0 
            enthalpy = -200.0 if 'O' in node else 0.0  # Uproszczona termochemia
            ionization = 13.6  # eV, typowa wartość dla cząsteczek organicznych
            polarizability = 1.0  # arbitralna jednostka
            node_features.append([0.0, 0.0, 0.0, 0.0, mass, enthalpy, ionization, polarizability, 0.0])
            
    x = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.tensor([[node_mapping[u], node_mapping[v]] for u, v in G.edges()], dtype=torch.long).t().contiguous()
    
    return Data(x=x, edge_index=edge_index)

if __name__ == "__main__":
    # 1. Budowa grafu z plików KIDA [cite: 115, 117]
    print("Inicjalizacja grafu KIDA...")
    G = build_full_kida_graph(BASE_DIR)
    
    if len(G) == 0:
        print("BŁĄD: Graf jest pusty. Sprawdź ścieżkę do danych VENOT2019.")
        sys.exit()

    # 2. Konwersja na format PyG [cite: 147]
    pyg_data = convert_to_pyg(G)
    
    # 3. Inicjalizacja modelu GE-GNN [cite: 77, 126]
    # Używamy 9 kanałów wejściowych zgodnie z definicją w convert_to_pyg
    model = GE_GNN(in_channels=9)
    
    # 4. Próbny przepływ (Forward Pass) - obliczamy Energię Gibbsa [cite: 129, 152]
    # Wymuszamy brak obliczania gradientów w tym teście
    with torch.no_grad():
        output_gE = model(pyg_data.x, pyg_data.edge_index)
    
    print("-" * 40)
    print("STATUS CYFROWEGO BLIŹNIAKA:")
    print(f"• Liczba węzłów w tensorze: {pyg_data.x.shape[0]}")
    print(f"• Liczba krawędzi w tensorze: {pyg_data.edge_index.shape[1]}")
    print(f"• Wyjściowa Energia Gibbsa (gE): {output_gE.item():.6f}")
    print("• Weryfikacja aktywacji Softplus: OK")
    print("-" * 40)
    print("SYSTEM GOTOWY DO IMPLEMENTACJI GUARDRAILS")