import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_mean_pool
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

class SimpleGINE(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()

        self.atom_encoder = AtomEncoder(hidden_dim)
        self.bond_encoder = BondEncoder(hidden_dim)

        self.conv1 = GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        ), edge_dim=hidden_dim)

        self.conv2 = GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        ), edge_dim=hidden_dim)

        self.conv3 = GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        ), edge_dim=hidden_dim)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        x = self.atom_encoder(batch.x)
        edge_attr = self.bond_encoder(batch.edge_attr)

        x = self.dropout(torch.relu(self.bn1(self.conv1(x, batch.edge_index, edge_attr))))
        x = self.dropout(torch.relu(self.bn2(self.conv2(x, batch.edge_index, edge_attr))))
        x = self.dropout(torch.relu(self.bn3(self.conv3(x, batch.edge_index, edge_attr))))

        x = global_mean_pool(x, batch.batch)

        return self.head(x).squeeze(1)