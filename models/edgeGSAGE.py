import torch
from torch_geometric.nn.conv import MessagePassing
import torch.nn as nn
import torch.nn.functional as F
from utils import get_activation


class edgeGSAGE(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_channels, activation, normalize_emb, aggr):
        super(edgeGSAGE, self).__init__(aggr=aggr)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_channels = edge_channels
        self.normalize_emb = normalize_emb
        self.message_lin = nn.Linear(in_channels + edge_channels, out_channels)
        self.update_lin = nn.Linear(in_channels + out_channels, out_channels)

        self.message_activation = get_activation(activation)
        self.update_activation = get_activation(activation)

    def forward(self, x, edge_attr, edge_index):
        num_nodes = x.size(0)
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=(num_nodes, num_nodes))

        return out

    def message(self, x_i, x_j, edge_attr, edge_index, size):
        m_i = torch.cat((x_j, edge_attr), dim=-1)
        m_i = self.message_activation(self.message_lin(m_i))
        return m_i

    def update(self, aggr_out, x):
        aggr_out = self.update_activation(self.update_lin(torch.cat((aggr_out, x), dim=-1)))
        if self.normalize_emb:
            aggr_out = F.normalize(aggr_out, p=2, dim=-1)
        return aggr_out
