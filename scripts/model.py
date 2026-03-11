import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn
from typing import Tuple, Union, Optional, List

class GE_GNN(nn.Module):
    """
    Gibbs Energy Graph Neural Network (GE-GNN).
    Predicts the excess Gibbs Free Energy (gE) of the planetary atmosphere
    based on the chemical reaction network topology and parameters.
    """
    def __init__(self, in_channels: int = 9, hidden_channels: int = 64, heads: int = 4, dropout_rate: float = 0.2):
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

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: Optional[torch.Tensor] = None, 
                return_latent: bool = False, return_attention: bool = False, stellar_flux: float = 1.0) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Forward pass of the model.

        Args:
            x (Tensor): Node features.
            edge_index (Tensor): Graph connectivity.
            batch (Tensor, optional): Batch vector.
            return_latent (bool): Whether to return latent node embeddings.
            return_attention (bool): Whether to return attention weights.
            stellar_flux (float): Multiplier for photochemical reaction rates.

        Returns:
            Tensor or Tuple: Predicted gE, and optionally embeddings/attention.
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # --- MODYFIKACJA CECH DLA REAKCJI FOTOCHEMICZNYCH (ITYPE 1-3) ---
        if stellar_flux != 1.0:
            # Mask logic:
            # Index 0: Node Type (1.0 = Reaction, 0.0 = Species)
            # Index 4: Reaction Type (for reactions), Mass (for species)
            # We want to scale features for Photochemical Reactions (Reaction Type 1-3)
            
            is_reaction = x[:, 0] > 0.5 
            reaction_type = x[:, 4]
            is_photochemical = (reaction_type >= 1.0) & (reaction_type <= 3.0)
            
            photo_mask = is_reaction & is_photochemical
            
            # Create a mask for features to scale. 
            # We scale indices 1, 2, 3 (A, B, C Arrhenius params)
            # We scale indices 1:4 to only affect reaction coefficients
            scale_mask = torch.zeros_like(x, dtype=torch.bool)
            scale_mask[:, 1:4] = True 
            
            # Apply mask
            final_mask = photo_mask.unsqueeze(1) & scale_mask
            
            # Apply scaling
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
        ret = [gE]
        if return_latent:
            ret.append(graph_embedding)
        if return_attention:
            ret.append((attn_edge_index, attn_weights))
            
        return ret[0] if len(ret) == 1 else tuple(ret)