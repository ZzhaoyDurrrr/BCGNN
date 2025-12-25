import torch
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import softmax
import torch.nn as nn
from torch_geometric.utils import add_self_loops, degree
from torch.nn.parameter import Parameter
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter
from utils import get_activation


class edgeGAT(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_channels, aggr, activation,correlation_num, normalize_emb,
                 heads=2, negative_slope=0.2, dropout=0, **kwargs):
        super(edgeGAT, self).__init__(node_dim=0, **kwargs, aggr=aggr)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_channels = edge_channels
        self.negative_slope = negative_slope
        self.heads = heads
        self.dropout = dropout
        self.correlation_num = correlation_num
        self.normalize_emb = normalize_emb

        self.message_lin = nn.Linear(in_channels + edge_channels, heads * out_channels)
        self.message_activation = get_activation(activation)

        self.lin_s = nn.Linear(in_channels, heads * out_channels)

        self.lin_m = nn.Linear(heads * out_channels, heads * out_channels)
        self.att = Parameter(torch.Tensor(1, heads, 2 * out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_s.weight)
        nn.init.xavier_uniform_(self.lin_m.weight)
        nn.init.xavier_uniform_(self.message_lin.weight)
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_attr, edge_index, size=None):
        num_nodes = x.size(0)
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=size)
        out = out.mean(dim=1)
        return out

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i): 
        H, C = self.heads, self.out_channels
        correlation_num = self.correlation_num

        m_i = torch.cat((x_j, edge_attr), dim=-1)
        m_i = self.message_activation(self.message_lin(m_i))

        x_i = self.lin_s(x_i)
        x_i = x_i.view(-1, H, C)
        m_i = self.lin_m(m_i)
        m_i = m_i.view(-1, H, C)
        x_j = self.lin_s(x_j)
        x_j = x_j.view(-1, H, C)
        alpha = torch.cat((x_i, m_i), dim=-1)
        alpha = (alpha * self.att).sum(axis=-1)  # [E, H]
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, size_i).unsqueeze(-1)  # [E, H ,1]

        out = x_j * alpha  # [E, H, C]
        return out

