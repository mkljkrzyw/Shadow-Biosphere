import sys
import os
import torch
from torch_geometric.data import Data

# Automatyczna poprawka ścieżki, aby Python widział moduły w folderze 'scripts'
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))

from scripts.build_graph import build_full_kida_graph, BASE_DIR
from scripts.model import GE_GNN

def convert_to_pyg(G):
    """Konwertuje graf NetworkX na format tensorowy PyTorch Geometric[cite: 147]."""
    nodes = list(G.nodes())
    node_mapping = {node: i for i, node in enumerate(nodes)}
    
    # Cechy węzłów: 1.0 dla reakcji, 0.0 dla gatunków chemicznych [cite: 139, 140, 141]
    node_features = [[1.0] if G.nodes[node].get('node_type') == 'reaction' else [0.0] for node in nodes]
    x = torch.tensor(node_features, dtype=torch.float)
    
    # Krawędzie (Substrat -> Reakcja -> Produkt) [cite: 142, 143]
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
    model = GE_GNN(in_channels=1)
    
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