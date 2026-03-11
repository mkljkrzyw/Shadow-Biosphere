import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn

class GE_GNN(nn.Module):
    def __init__(self, in_channels=4, hidden_channels=64, heads=4, dropout_rate=0.2):
        super(GE_GNN, self).__init__()
        self.dropout_rate = dropout_rate
        # KRYTYCZNE: Utrzymujemy Softplus dla zachowania różniczkowalności termodynamicznej (Guardrails)
        self.activation = nn.Softplus()

        # 1. Learnable Input Embedding
        self.node_emb = nn.Linear(in_channels, hidden_channels)

        # 2. GATv2 Layer (Graph Attention - Serce XAI)
        self.conv1 = gnn.GATv2Conv(hidden_channels, hidden_channels // heads, heads=heads)
        self.norm1 = gnn.LayerNorm(hidden_channels)

        # 3. SAGEConv Layer (Sąsiedztwo)
        self.conv2 = gnn.SAGEConv(hidden_channels, hidden_channels)
        self.norm2 = gnn.LayerNorm(hidden_channels)

        # 4. Deeper FC Head (Wejście to x2, bo łączymy Mean i Max pooling)
        self.fc1 = nn.Linear(hidden_channels * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x, edge_index, batch=None, return_latent=False, return_attention=False, stellar_flux=1.0):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # --- MODYFIKACJA CECH DLA REAKCJI FOTOCHEMICZNYCH (ITYPE 1-3) ---
        # Reakcje fotochemiczne mają reaction_type = 1, 2, 3 (z plików reactions_1.dat, reactions_2.dat, reactions_3.dat)
        # Cecha reaction_type jest na pozycji 4 (indeks 4) w tensorze cech
        # Modyfikujemy cechy wejściowe dla reakcji ITYPE 1-3: x[reakcje_foto] *= stellar_flux
        # Uwaga: mnożymy tylko cechy związane z reakcjami, nie typ węzła (indeks 0) ani współczynniki A,B,C (indeksy 1-3)
        if stellar_flux != 1.0:
            # Znajdź indeksy węzłów reakcji (typ węzła = 1.0 na pozycji 0)
            reaction_mask = x[:, 0] > 0.5  # Węzły reakcji mają pierwszą cechę = 1.0
            # Znajdź reakcje fotochemiczne (reaction_type = 1, 2, 3)
            photo_mask = torch.logical_and(reaction_mask, torch.logical_and(x[:, 4] >= 1.0, x[:, 4] <= 3.0))
            
            # Tworzymy maskę dla cech do modyfikacji (wszystkie kolumny od 1 do końca)
            # Używamy broadcastingu do stworzenia maski 2D
            feature_mask = torch.zeros_like(x, dtype=torch.bool)
            feature_mask[:, 1:] = True  # Wszystkie cechy od indeksu 1
            
            # Łączymy maski: tylko cechy reakcji fotochemicznych od indeksu 1
            final_mask = photo_mask.unsqueeze(1) & feature_mask
            
            # Stosujemy modyfikację bez operacji in-place
            x = torch.where(final_mask, x * stellar_flux, x)

        # --- WARSTWA WEJŚCIOWA ---
        x = self.activation(self.node_emb(x))

        # --- GATv2 (ATTENTION) ze SKIP CONNECTION ---
        # GATv2 zwraca tensor cech oraz krotkę: (indeksy krawędzi, wagi uwagi)
        x_out, (attn_edge_index, attn_weights) = self.conv1(x, edge_index, return_attention_weights=True)
        x = x + x_out  # Skip Connection (ResNet style)
        x = self.norm1(x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout_rate, training=True) # Monte Carlo Dropout

        # --- SAGEConv ze SKIP CONNECTION ---
        x_out = self.conv2(x, edge_index)
        x = x + x_out  # Skip Connection
        x = self.norm2(x)
        x_latent_nodes = self.activation(x)
        x_latent_nodes = F.dropout(x_latent_nodes, p=self.dropout_rate, training=True)

        # --- MULTI-SCALE POOLING ---
        pool_mean = gnn.global_mean_pool(x_latent_nodes, batch)
        pool_max = gnn.global_max_pool(x_latent_nodes, batch)
        graph_embedding = torch.cat([pool_mean, pool_max], dim=1) # Konkatenacja

        # --- DEEPER FC HEAD ---
        out = self.activation(self.fc1(graph_embedding))
        out = F.dropout(out, p=self.dropout_rate, training=True)
        gE = self.fc2(out)

        # --- ZARZĄDZANIE WYJŚCIAMI (Zależnie od potrzeb Dashboardu/Treningu) ---
        if return_attention and return_latent:
            return gE, graph_embedding, (attn_edge_index, attn_weights)
        elif return_latent:
            return gE, graph_embedding
        elif return_attention:
            return gE, (attn_edge_index, attn_weights)

        return gE