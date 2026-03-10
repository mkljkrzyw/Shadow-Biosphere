import torch
import torch.nn as nn
import torch_geometric.nn as gnn

class GE_GNN(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=16):
        super(GE_GNN, self).__init__()
        # Wykorzystujemy warstwy Message Passing do wymiany informacji w grafie [cite: 78, 149]
        # SAGEConv dobrze radzi sobie z topologią sieci chemicznych [cite: 16]
        self.conv1 = gnn.SAGEConv(in_channels, hidden_channels)
        self.conv2 = gnn.SAGEConv(hidden_channels, 8)
        
        # Ostatnia warstwa musi wyrzucać dokładnie jedną wartość: energię swobodną Gibbsa [cite: 86, 111, 129]
        self.fc = nn.Linear(8, 1)
        
        # Używamy gładkiej funkcji softplus zamiast ReLU, aby umożliwić różniczkowanie [cite: 108, 134, 135]
        self.activation = nn.Softplus() 

    def forward(self, x, edge_index, batch=None):
        # Jeśli nie podano batcha (pojedynczy graf), tworzymy go automatycznie
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long)
            
        # Proces Message Passing [cite: 149]
        x = self.activation(self.conv1(x, edge_index))
        x = self.activation(self.conv2(x, edge_index))
        
        # Agregacja (pooling) wszystkich węzłów do jednego wektora stanu atmosfery [cite: 81]
        x = gnn.global_mean_pool(x, batch)
        
        # Wynik: molowa nadmiarowa energia swobodna Gibbsa (RTgE) [cite: 129]
        return self.fc(x)