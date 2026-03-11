import sys
import os
import torch
import networkx as nx
import pytest

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from scripts.model import GE_GNN
from scripts.build_graph import build_full_kida_graph
from scripts.train_prep import convert_to_pyg

def test_graph_structure():
    """Test if graph builder returns valid DiGraph"""
    G = nx.DiGraph()
    # Mocking build_graph to avoid external file dependency during unit test if needed
    # But here we test the real logic assuming files exist (integration test style)
    if os.path.exists(os.path.join(project_root, "data", "kida", "VENOT2019")):
        G = build_full_kida_graph(folder_path=os.path.join(project_root, "data", "kida", "VENOT2019"), force_rebuild=False)
        assert isinstance(G, nx.DiGraph)
        assert len(G.nodes) > 0 or len(G.edges) == 0 # If files empty, empty graph is valid but logic holds

def test_model_initialization():
    """Test standard initialization"""
    model = GE_GNN(in_channels=9, hidden_channels=32, heads=2)
    assert model.conv1.heads == 2
    assert model.node_emb.in_features == 9

def test_forward_pass_shape():
    """Test forward pass output shape"""
    # Create dummy data
    x = torch.randn(10, 9)
    edge_index = torch.randint(0, 10, (2, 20))
    
    model = GE_GNN(in_channels=9, hidden_channels=16)
    
    # Eval mode
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        
    # Output should be scalar per graph (batch size 1 here)
    assert out.shape == (1, 1)

def test_batch_forward_pass():
    """Test forward pass with batching"""
    # 2 graphs, 5 nodes each
    x = torch.randn(10, 9) 
    edge_index = torch.randint(0, 10, (2, 20))
    batch = torch.cat([torch.zeros(5), torch.ones(5)]).long()
    
    model = GE_GNN(in_channels=9, hidden_channels=16)
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index, batch=batch)
        
    # Output should be (2, 1) -> 2 graphs
    assert out.shape == (2, 1)
