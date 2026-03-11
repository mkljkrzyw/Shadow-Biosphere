import networkx as nx
import os
import glob

# Ścieżka do danych VENOT2019 [cite: 117]
BASE_DIR = os.path.join("data", "kida", "VENOT2019")

def is_chemical_species(token):
    """Sprawdza, czy dany ciąg jest nazwą chemiczną, a nie liczbą/współczynnikiem."""
    if token.lower() in ['none', '', 'e-', 'e']:
        return False
    try:
        # Jeśli daje się zamienić na float, to jest to parametr fizyczny (np. 9.967e-11)
        float(token)
        return False
    except ValueError:
        # Jeśli wyrzuca błąd, to jest to nazwa chemiczna (np. 1CH2, C2H2)
        return True

def parse_kida_line(line):
    """Parsuje linię KIDA, zachowując cząsteczki i filtrując parametry Arrheniusa."""
    if line.startswith('!') or len(line.strip()) < 10:
        return None
    
    parts = line.split()
    # Substraty: kolumny 0-1 [cite: 142]
    substrates = [s for s in parts[0:2] if is_chemical_species(s)]
    
    # Produkty: kolumny 2-4 [cite: 142]
    products = [p for p in parts[2:5] if is_chemical_species(p)]
    
    try:
        # Współczynniki szybkości reakcji posłużą jako wagi krawędzi [cite: 120]
        coeffs = {'A': float(parts[5]), 'B': float(parts[6]), 'C': float(parts[7])}
    except (IndexError, ValueError):
        coeffs = {'A': 0.0, 'B': 0.0, 'C': 0.0}
        
    return {'substrates': substrates, 'products': products, 'coeffs': coeffs}

def build_full_kida_graph(folder_path):
    """Buduje skierowany graf dwudzielny z zestawu VENOT2019[cite: 118, 138]."""
    G = nx.DiGraph()
    reaction_files = glob.glob(os.path.join(folder_path, "reactions_*.dat"))
    
    total_rxns = 0
    for file_path in reaction_files:
        # Wyodrębnij numer typu reakcji z nazwy pliku (reactions_1.dat -> 1, reactions_2.dat -> 2, itd.)
        file_name = os.path.basename(file_path)
        reaction_type = int(file_name.split('_')[1].split('.')[0])  # 1-7
        
        with open(file_path, 'r') as f:
            for line in f:
                rxn = parse_kida_line(line)
                if rxn:
                    rxn_id = f"R_{total_rxns}"
                    # Węzeł typu 2: Reakcja [cite: 141] z typem reakcji
                    G.add_node(rxn_id, node_type='reaction', coeffs=rxn['coeffs'], reaction_type=reaction_type)
                    
                    # Węzły typu 1: Cząsteczki [cite: 140]
                    for s in rxn['substrates']:
                        if not G.has_node(s): G.add_node(s, node_type='species')
                        G.add_edge(s, rxn_id) # Substrat -> Reakcja [cite: 142]
                        
                    for p in rxn['products']:
                        if not G.has_node(p): G.add_node(p, node_type='species')
                        G.add_edge(rxn_id, p) # Reakcja -> Produkt [cite: 142]
                    total_rxns += 1
    return G

if __name__ == "__main__":
    if os.path.exists(BASE_DIR):
        full_graph = build_full_kida_graph(BASE_DIR)
        species = [n for n, d in full_graph.nodes(data=True) if d.get('node_type') == 'species']
        reactions = [n for n, d in full_graph.nodes(data=True) if d.get('node_type') == 'reaction']
        
        print("-" * 30)
        print("STATUS GRAFU (KROK 1 ZAKOŃCZONY):")
        print(f"• Cząsteczki (Species): {len(species)}") 
        print(f"• Reakcje: {len(reactions)}") # Oczekiwane 181 [cite: 118]
        print(f"• Powiązania (Edges): {full_graph.number_of_edges()}")
        print("-" * 30)
        
        if reactions:
            ex_r = reactions[0]
            print(f"Weryfikacja {ex_r}: {list(full_graph.predecessors(ex_r))} -> {list(full_graph.successors(ex_r))}")
    else:
        print(f"BŁĄD: Katalog {BASE_DIR} nie istnieje.")