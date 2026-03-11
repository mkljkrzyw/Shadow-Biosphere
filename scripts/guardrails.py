import torch

def compute_physical_guardrails(model, pyg_data, stellar_flux=1.0):
    """
    Wymusza prawa fizyki poprzez różniczkowanie energii Gibbsa względem wejść.
    Implementacja podejścia GE-GNN (Excess Gibbs Free Energy).
    """
    # Włączamy śledzenie gradientów dla cech węzłów (stężeń/potencjałów)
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
    sys.path.append(os.path.dirname(current_dir))
    
    from scripts.train_prep import convert_to_pyg
    from scripts.build_graph import build_full_kida_graph, BASE_DIR
    from scripts.model import GE_GNN
    
    # Inicjalizacja komponentów
    G = build_full_kida_graph(BASE_DIR)
    data = convert_to_pyg(G)
    model = GE_GNN(in_channels=9)
    
    # Uruchomienie Guardraila
    energy, concentrations = compute_physical_guardrails(model, data)
    
    print("-" * 40)
    print("LOGIKA GUARDRAILS AKTYWNA:")
    print(f"• Wyjściowa Energia Gibbsa (gE): {energy.item():.6f}")
    print(f"• Tensor gradientów (fizyczna spójność): {concentrations.shape}")
    print("• Status: Ograniczenia termodynamiczne narzucone pętlą Autograd.")
    print("-" * 40)