import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))

from scripts.model import GE_GNN
from scripts.build_graph import build_full_kida_graph, BASE_DIR
from scripts.train_prep import convert_to_pyg
from scripts.guardrails import compute_physical_guardrails

def create_abiotic_dataset(base_data, num_samples=300):
    """Generuje szum dla martwych planet (Target gE = 0)"""
    dataset = []
    for _ in range(num_samples):
        new_data = base_data.clone()
        noise = torch.randn_like(new_data.x) * 0.2
        mask = (new_data.x[:, 0] == 0.0).float().unsqueeze(1)
        new_data.x = new_data.x + (noise * mask)
        dataset.append(new_data)
    return dataset

def create_mentor_dataset(base_data, G, num_samples=100):
    """Generuje zbiór na podstawie scenariuszy Mentorki (Target gE > Margin)"""
    dataset = []
    nodes = list(G.nodes())
    
    # Sygnatury mentorki
    scenarios = [
        ['O2', 'CH4'],         # Ziemia
        ['CH4', 'CO2', 'CH3'], # K2-18b (zastępcze dla DMS)
        ['PH3', 'P']           # Wenus
    ]
    
    for _ in range(num_samples):
        for scenario in scenarios:
            new_data = base_data.clone()
            for species in scenario:
                if species in nodes:
                    idx = nodes.index(species)
                    # Wstrzykujemy potężną anomalię (biologiczne pompowanie gazu)
                    new_data.x[idx, 0] += torch.abs(torch.randn(1) * 5.0 + 5.0).item()
            dataset.append(new_data)
    return dataset

def train_backend():
    print("--- INICJALIZACJA TRENINGU: CONTRASTIVE LEARNING (MENTOR DATA) ---")
    G = build_full_kida_graph(BASE_DIR)
    pyg_data = convert_to_pyg(G)
    
    print("[SYSTEM] Generowanie tła abiotycznego (300 próbek)...")
    abiotic_dataset = create_abiotic_dataset(pyg_data, 300)
    
    print("[SYSTEM] Wstrzykiwanie ZBIORU MENTORKI jako pewnych anomalii (300 próbek)...")
    mentor_dataset = create_mentor_dataset(pyg_data, G, 100) # 100 * 3 scenariusze = 300
    
    # Tworzymy osobne loadery
    loader_abiotic = DataLoader(abiotic_dataset, batch_size=32, shuffle=True)
    loader_mentor = DataLoader(mentor_dataset, batch_size=32, shuffle=True)
    
    model = GE_GNN(in_channels=9, hidden_channels=64, heads=4)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    epochs = 40
    margin = 5.0 # Wymagamy, by anomalia mentorki miała wynik gE co najmniej 5.0
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        # Zipujemy oba zbiory - uczymy model rozróżniać martwe od żywego w locie
        for batch_abio, batch_mentor in zip(loader_abiotic, loader_mentor):
            optimizer.zero_grad()
            
            # 1. Przerób martwą naturę
            gE_abio, conc_abio = compute_physical_guardrails(model, batch_abio)
            loss_abio = torch.mean(torch.abs(gE_abio)) # Ma dążyć do 0
            
            # 2. PINN: Mass Balance Loss (Nowość!)
            # Sprawdzamy, czy model "produkuje" masę z niczego
            # conc_abio to gradienty d(gE)/dx, gdzie x[:, 4] to masa
            # Bierzemy tylko gradient względem masy (indeks 4)
            mass_gradients = conc_abio[:, 4]  # Gradienty względem masy
            masses = batch_abio.x[:, 4]       # Wartości mas
            # Strata bilansu masy: suma(mass_gradients * masses) powinna być ~0
            predicted_mass_flow = torch.sum(mass_gradients * masses)
            loss_physics = torch.abs(predicted_mass_flow) * 0.5
            
            # 3. Przerób dane mentorki
            gE_mentor, conc_mentor = compute_physical_guardrails(model, batch_mentor)
            # Contrastive Margin Loss: Jeśli życie nie wybija gE powyżej marginesu, karzemy model!
            loss_mentor = torch.mean(torch.relu(margin - torch.abs(gE_mentor)))
            
            # Sumujemy straty
            loss = loss_abio + loss_physics + loss_mentor
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:02d}/{epochs} | Loss: {total_loss/len(loader_abiotic):.4f} | System uczy się odróżniać Zbiór Mentorki od tła.")
            
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/ge_gnn_trained.pth")
    print("\n[SUKCES] Model zintegrował wiedzę Mentorki! Zapisano wagi.")

if __name__ == "__main__":
    train_backend()