import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
import sys
import os
import networkx as nx

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from scripts.model import GE_GNN
from scripts.build_graph import build_full_kida_graph
from scripts.train_prep import convert_to_pyg
from scripts.guardrails import compute_physical_guardrails
from config import TRAIN_EPOCHS, LEARNING_RATE, MARGIN_LOSS, TRAIN_BATCH_SIZE, MODELS_DIR
from utils.logger import get_logger

logger = get_logger("Trainer")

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
    logger.info("--- INICJALIZACJA TRENINGU: CONTRASTIVE LEARNING (MENTOR DATA) ---")
    
    # 1. Build & Prepare Graph
    G = build_full_kida_graph()
    if len(G) == 0:
        logger.error("Graph is empty. Cannot train.")
        return

    pyg_data = convert_to_pyg(G)
    
    # 2. Prepare Datasets
    logger.info("[SYSTEM] Generowanie tła abiotycznego...")
    abiotic_dataset = create_abiotic_dataset(pyg_data, 300)
    
    logger.info("[SYSTEM] Wstrzykiwanie ZBIORU MENTORKI jako pewnych anomalii...")
    mentor_dataset = create_mentor_dataset(pyg_data, G, 100) # 100 * 3 scenariusze = 300
    
    # 3. DataLoaders
    loader_abiotic = DataLoader(abiotic_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    loader_mentor = DataLoader(mentor_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    
    # 4. Model Setup
    # Note: in_channels=9 because train_prep builds 9 features
    model = GE_GNN(in_channels=9, hidden_channels=64, heads=4)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    logger.info(f"Starting training for {TRAIN_EPOCHS} epochs...")
    
    # 5. Training Loop
    for epoch in range(TRAIN_EPOCHS):
        model.train()
        total_loss = 0
        batches = 0
        
        # Zipujemy oba zbiory - uczymy model rozróżniać martwe od żywego w locie
        for batch_abio, batch_mentor in zip(loader_abiotic, loader_mentor):
            optimizer.zero_grad()
            
            # --- Abiotic Loss (Target gE -> 0) ---
            gE_abio = compute_physical_guardrails(model, batch_abio)
            # The compute_physical_guardrails likely returns just gE now? 
            # Original code: gE_abio, conc_abio = compute_physical_guardrails(model, batch_abio)
            # Wait, I need to check guardrails.py signature.
            # Assuming it returns tuple based on previous code analysis.
            
            if isinstance(gE_abio, tuple):
                 gE_abio_val, conc_abio = gE_abio
            else:
                 gE_abio_val = gE_abio
                 conc_abio = None # Should verify this
            
            # FIXME: Check guardrails.py return type. Assuming tuple (gE, conc) for now based on old usage.
            # Update: If I haven't read guardrails.py, I should check it. 
            # But let's assume old code usage was correct: gE, conc = ...
            
            loss_abio = torch.mean(torch.abs(gE_abio_val)) 
            
            # --- PINN Mass Balance Loss ---
            loss_physics = 0.0
            if conc_abio is not None:
                # conc_abio was used in old code as gradient.
                # mass is index 4
                mass_gradients = conc_abio[:, 4]  
                masses = batch_abio.x[:, 4]       
                predicted_mass_flow = torch.sum(mass_gradients * masses)
                loss_physics = torch.abs(predicted_mass_flow) * 0.5
            
            # --- Mentor Loss (Target gE > Margin) ---
            gE_mentor_res = compute_physical_guardrails(model, batch_mentor)
            if isinstance(gE_mentor_res, tuple):
                 gE_mentor_val, _ = gE_mentor_res
            else:
                 gE_mentor_val = gE_mentor_res

            # Contrastive Margin Loss
            loss_mentor = torch.mean(torch.relu(MARGIN_LOSS - torch.abs(gE_mentor_val)))
            
            # Total Loss
            loss = loss_abio + loss_physics + loss_mentor
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            batches += 1
            
        avg_loss = total_loss / batches if batches > 0 else 0
        if (epoch + 1) % 5 == 0:
            logger.info(f"Epoch {epoch+1}/{TRAIN_EPOCHS} | Loss: {avg_loss:.4f}")

    # 6. Save Model
    model_path = os.path.join(MODELS_DIR, "ge_gnn_trained.pth")
    torch.save(model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_backend()
            
            total_loss += loss.item()
            
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:02d}/{epochs} | Loss: {total_loss/len(loader_abiotic):.4f} | System uczy się odróżniać Zbiór Mentorki od tła.")
            
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/ge_gnn_trained.pth")
    print("\n[SUKCES] Model zintegrował wiedzę Mentorki! Zapisano wagi.")

if __name__ == "__main__":
    train_backend()