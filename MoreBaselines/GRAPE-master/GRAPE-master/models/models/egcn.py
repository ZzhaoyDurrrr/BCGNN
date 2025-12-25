import torch
from torch.nn import Parameter
from torch_scatter import scatter_add
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_remaining_self_loops

from torch.nn.init import xavier_uniform_, zeros_

import torch.nn as nn
import torch.nn.functional as F

class EGCNConv(MessagePassing):
    # form https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/nn/conv/gcn_conv.html#GCNConv
    def __init__(self, in_channels, out_channels,
                 edge_channels, edge_mode,
                 improved=False, cached=False,
                 bias=True, **kwargs):
        super(EGCNConv, self).__init__(aggr='add', **kwargs) # 使用的是add的聚合函数

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.improved = improved
        self.cached = cached
        self.edge_mode = edge_mode

        # 使用Parameter函数 当在模型中定义一个 Parameter 对象时 它会被自动添加到模型的参数列表中

        # Parameter()函数 在创建模型实例后，我们可以通过调用模型的 parameters() 方法来访问模型的可学习参数。这个方法返回一个生成器，可以遍历模型中所有的可学习参数。
        # for param in model.parameters(): 就可以查看所有模型中的参数
        self.weight = Parameter(torch.Tensor(in_channels, out_channels)) 

        if bias: # 如果有偏置项 调用Parameter()加入偏置项b向量
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        if self.edge_mode == 0:
            self.attention_lin = nn.Linear(2 * out_channels + edge_channels, 1) # 输出一个标量  输入有两个点的Node embedding和一个边的edge embedding
        elif self.edge_mode == 1:
            self.message_lin = nn.Linear(2 * out_channels + edge_channels, out_channels) # 有多个类别的输出
        
        # ? 这里的全连接层为什么是out_channels而不是in_channels?
        
        self.reset_parameters()

    def reset_parameters(self):
        xavier_uniform_(self.weight)
        zeros_(self.bias)
        self.cached_result = None
        self.cached_num_edges = None

    # 注意这里是定义了静态方法 因此不需要self关键字 Python中静态方法均使用装饰器@staticmethod进行定义
    # 用度矩阵去归一化
    @staticmethod
    def norm(edge_index, num_nodes, edge_weight=None, improved=False,
             dtype=None):
        if edge_weight is None:
            edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                     device=edge_index.device)

        fill_value = 1 if not improved else 2
        
        # 作者给出了添加自环的备注 说明有可能会有更好的效果
        # edge_index, edge_weight = add_remaining_self_loops( 
        # edge_index, edge_weight, fill_value, num_nodes)

        row, col = edge_index
        deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)

        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

    # 一种前向传播方法（用）
    def forward(self, x, edge_attr, edge_index, edge_weight=None):
        """"""
        x = torch.matmul(x, self.weight)

        if self.cached and self.cached_result is not None:
            if edge_index.size(1) != self.cached_num_edges:
                raise RuntimeError(
                    'Cached {} number of edges, but found {}. Please '
                    'disable the caching behavior of this layer by removing '
                    'the `cached=True` argument in its constructor.'.format(
                        self.cached_num_edges, edge_index.size(1)))

        if not self.cached or self.cached_result is None:
            self.cached_num_edges = edge_index.size(1)
            edge_index, norm = self.norm(edge_index, x.size(0), edge_weight,
                                         self.improved, x.dtype)
            self.cached_result = edge_index, norm

        edge_index, norm = self.cached_result

        return self.propagate(edge_index, x=x, edge_attr = edge_attr, norm = norm)

    # message接受源节点x和目标节点y,边特征和归一化的边权重,
    # 当edge_mode == 0时，它将源节点特征、目标节点特征和边特征拼接在一起，并通过一个线性层计算注意力系数，然后将注意力系数乘以目标节点特征得到消息。
    # 当edge_mode == 1时，它将源节点特征、目标节点特征和边特征拼接在一起，并通过一个线性层计算消息。

    def message(self, x_i, x_j, edge_attr, norm):
        if self.edge_mode == 0: 
            attention = self.attention_lin(torch.cat((x_i, x_j, edge_attr),dim=-1)) # attention是注意力系数
            m_j = attention * x_j # 生成最后的消息（单输出）
        elif self.edge_mode == 1:
            m_j = torch.cat((x_i, x_j, edge_attr),dim=-1)
            m_j = self.message_lin(m_j) # 直接通过全连接层计算消息（多类别输出）
        return norm.view(-1, 1) * m_j

    def update(self, aggr_out, x):# 更新节点 x是原始节点特征 aggr_out
        # print(aggr_out)
        if self.bias is not None: # 如果有偏置项
            aggr_out = aggr_out + self.bias
        if self.edge_mode == 0: # 如果是第一类边
            aggr_out = aggr_out + x
        return aggr_out

    def __repr__(self):
        return '{}({}, {})'.format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)