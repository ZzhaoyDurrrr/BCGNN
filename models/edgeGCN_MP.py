import torch
from torch_geometric.nn.conv import MessagePassing
import torch.nn as nn
import torch.nn.functional as F
from utils import get_activation
from torch_scatter import scatter_add


# edgeGCN - Message Passing
class edgeGCN(MessagePassing):
    def __init__(self,in_channels,out_channels,edge_channels,aggr,activation,normalize_emb):
        super(edgeGCN,self).__init__(aggr=aggr)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_channels = edge_channels
        self.normalize_emb = normalize_emb
        # 定义线性变换函数
        # 变更x的size 再做message-aggregate

        self.lin = nn.Linear(in_channels, out_channels)
        self.message_lin = nn.Linear(out_channels+edge_channels, out_channels)  # x-node的维数
        self.update_lin = nn.Linear(out_channels, out_channels)

        self.message_activation = get_activation(activation)
        self.update_activation = get_activation(activation)
    
    @staticmethod
    def norm(edge_index, num_nodes, edge_weight=None, dtype=None):
        if edge_weight is None:
            edge_weight = torch.ones((edge_index.size(1),),dtype=dtype).to('cuda')

        row, col = edge_index
        deg = scatter_add(edge_weight,row,dim=0,dim_size=num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

    def forward(self, x, edge_attr, edge_index, edge_weight=None):
        edge_index, norm = self.norm(edge_index, x.size(0), edge_weight, x.dtype)
        x = self.lin(x)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, norm=norm)

    def message(self,x_i,x_j,edge_attr,norm):
        m_i = torch.cat((x_j, edge_attr), dim=-1)
        m_i = self.message_activation(self.message_lin(m_i))

        return norm.view(-1,1) * x_i * m_i

    def update(self, aggr_out, x):
        if self.normalize_emb:
            aggr_out = F.normalize(aggr_out, p=2, dim=-1)
        aggr_out = self.update_activation(self.update_lin(aggr_out))

        return aggr_out