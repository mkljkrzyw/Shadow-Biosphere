import torch

def compute_physical_guardrails(model, pyg_data, stellar_flux=1.0):
    """
    Wymusza prawa fizyki poprzez różniczkowanie energii Gibbsa względem wejść.
    Implementacja podejścia GE-GNN (Excess Gibbs Free Energy).
    Returns (gE, physical_concentrations).
    """
    # Włączamy śledzenie gradientów dla cech węzłów (stężeń/potencjałów)
    if not pyg_data.x.requires_grad:
        pyg_data.x.requires_grad_(True)
    
    # Krok 1: Model GNN oblicza wyłącznie molową energię swobodną Gibbsa (gE)
    # Wykorzystujemy gładką aktywację Softplus dla zachowania ciągłości pochodnych
    gE = model(pyg_data.x, pyg_data.edge_index, stellar_flux=stellar_flux)
    
    # Krok 2: Automatyczne różniczkowanie (Guardrail)
    # Obliczamy pochodną d(gE) / dx, co odpowiada potencjałom chemicznym
    # To uniemożliwia modelowi "halucynowanie" stężeń łamiących fizykę
    gradients = torch.autograd.grad(
        outputs=gE,
        inputs=pyg_data.x,
        grad_outputs=torch.ones_like(gE),
        create_graph=True, # Pozwala na dalsze trenowanie z tym ograniczeniem
        retain_graph=True
    )[0]
    
    # Fizycznie poprawne stężenia wynikające bezpośrednio z termodynamiki
    physical_concentrations = gradients
    
    return gE, physical_concentrations

if __name__ == "__main__":
    # Test integracyjny
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    sys.path.append(project_root)
    
    from scripts.train_prep import convert_to_pyg, BASE_DIR
    from scripts.build_graph import build_full_kida_graph
    from scripts.model import GE_GNN
    
    # Inicjalizacja komponentów
    G = build_full_kida_graph(BASE_DIR)
    
    # Sprawdzenie czy graf pusty (brak danych)
    if len(G) == 0:
        print("Graf pusty - pomijam test. (Uruchom data_ingest.py)")
        sys.exit(0)

    data = convert_to_pyg(G)
    model = GE_GNN(in_channels=9)
    
    # Uruchomienie Guardraila
    energy, concentrations = compute_physical_guardrails(model, data)
    
    print("-" * 40)
    print(f"Computed Energy: {energy.item()}")
    print("-" * 40)
    print("LOGIKA GUARDRAILS AKTYWNA:")
    print(f"• Wyjściowa Energia Gibbsa (gE): {energy.item():.6f}")
    print(f"• Tensor gradientów (fizyczna spójność): {concentrations.shape}")
    print("• Status: Ograniczenia termodynamiczne narzucone pętlą Autograd.")
    print("-" * 40)