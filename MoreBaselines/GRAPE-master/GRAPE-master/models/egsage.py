import torch
from torch.nn import Parameter
from torch_scatter import scatter_add
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_remaining_self_loops
import pandas as pd


from torch.nn.init import xavier_uniform_, zeros_

import torch.nn as nn
import torch.nn.functional as F
from uci.uci_data import create_edge, create_edge_attr, create_node
from utils.utils import get_activation

class EGraphSage(MessagePassing):
    """Non-minibatch version of GraphSage."""
    def __init__(self, in_channels, out_channels,
                 edge_channels, activation, edge_mode,
                 normalize_emb,
                 aggr):
        super(EGraphSage, self).__init__(aggr=aggr)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_channels = edge_channels
        self.edge_mode = edge_mode
        
        # 一般有*2的说明是在消息聚合的时候是X_i和X_j以及edge都用上了 因此有2*in_channel+edge_channel
        
        # edge_mode 单输出消息/多输出消息 单输出就是Attention系数

        if edge_mode == 0:
            self.message_lin = nn.Linear(in_channels, out_channels)
            self.attention_lin = nn.Linear(2 * in_channels + edge_channels, 1)
        elif edge_mode == 1:
            self.message_lin = nn.Linear(in_channels + edge_channels, out_channels)
        elif edge_mode == 2:
            self.message_lin = nn.Linear(2 * in_channels + edge_channels, out_channels)
        elif edge_mode == 3:
            self.message_lin = nn.Sequential(
                    nn.Linear(2 * in_channels + edge_channels, out_channels),
                    get_activation(activation),
                    nn.Linear(out_channels, out_channels),
                    ) # 在MLP中加一层隐藏层
        elif edge_mode == 4:
            self.message_lin = nn.Linear(in_channels, out_channels*edge_channels)
        elif edge_mode == 5:
            self.message_lin = nn.Linear(2*in_channels, out_channels*edge_channels)

        # 更新节点的状态 
        self.agg_lin = nn.Linear(in_channels + out_channels, out_channels)

        self.message_activation = get_activation(activation)
        self.update_activation = get_activation(activation)
        self.normalize_emb = normalize_emb

    # forward()函数最后返回的经过一次前向传播后的节点特征矩阵 == [N,out_channelsx]
    def forward(self, x, edge_attr, edge_index):
        num_nodes = x.size(0)
        # x has shape [N, in_channels]
        # edge_index has shape [2, E] E是边数 之前在mask中只保留了一半 所以就是E

        return self.propagate(edge_index, x=x, edge_attr = edge_attr, size=(num_nodes, num_nodes))

    # 注意X_i的生成方法 如果有一个完整的节点特征矩阵X 那么X_i就是 X[edge_index[0]] (是自然的)
    def message(self, x_i, x_j, edge_attr, edge_index, size):
        # x_j has shape [E, in_channels] 有多少条边 in_channels是Node embedding的维数
        # edge_index has shape [2, E]
        if self.edge_mode == 0: # x_i x_j 都是[E,in_channels]
            attention = self.attention_lin(torch.cat((x_i, x_j, edge_attr),dim=-1))
            m_j = attention * self.message_activation(self.message_lin(x_j))
        # 相对于EGCN中的message生成 此处的最主要区别就是EGSAGE的消息是经过激励函数的 是非线性的
        # 以及这里加上了edge_mode为1时 消息只聚合当前节点于边特征的情况
        elif self.edge_mode == 1:
            m_j = torch.cat((x_j, edge_attr), dim=-1)
            m_j = self.message_activation(self.message_lin(m_j)) # message维度始终限制在out_channels
        elif self.edge_mode == 2 or self.edge_mode == 3:
            m_j = torch.cat((x_i, x_j, edge_attr), dim=-1)
            m_j = self.message_activation(self.message_lin(m_j))
        elif self.edge_mode == 4:
            E = x_j.shape[0]
            w = self.message_lin(x_j)
            w = self.message_activation(w)
            w = torch.reshape(w, (E,self.out_channels,self.edge_channels))
            m_j = torch.bmm(w, edge_attr.unsqueeze(-1)).squeeze(-1)
        elif self.edge_mode == 5:
            E = x_j.shape[0]
            w = self.message_lin(torch.cat((x_i,x_j),dim=-1))
            w = self.message_activation(w)
            w = torch.reshape(w, (E,self.out_channels,self.edge_channels))
            m_j = torch.bmm(w, edge_attr.unsqueeze(-1)).squeeze(-1)
        return m_j # 返回一个消息矩阵

    def update(self, aggr_out, x):
        # aggr_out has shape [N, out_channels] 输出是[节点数,输出向量维数]的矩阵
        # x has shape [N, in_channels] x是原始节点特征
        aggr_out = self.update_activation(self.agg_lin(torch.cat((aggr_out, x),dim=-1)))
        if self.normalize_emb:
            aggr_out = F.normalize(aggr_out, p=2, dim=-1)
        return aggr_out

if __name__ == '__main__':
    dataframe_orin = pd.read_csv("D:/论文/Graph/GRAPE-master/GRAPE-master/uci/wine+quality/winequality-white.csv",sep = ';')
    dataframe = dataframe_orin.iloc[:10]
    print(dataframe.shape)
    Node = create_node(dataframe,0) # 红酒里面的样本只需要全1即可 10*12
    # print(Node)
    Edge = create_edge(dataframe)
    # print(Edge) 
    # edge_index [1,1,1,2,2,2,3,4,5,3,4,5] 
    #          & [3,4,5,3,4,5,1,1,1,2,2,2] 生成了边矩阵
    Edge_attr = create_edge_attr(dataframe)
    # print(Edge_attr) Edge_index是关键
    edge_attr = torch.tensor(Edge_attr)
    # train_edge_mask 中的prob表示的是已知的边 
    # print(get_known_mask(0.7,int(edge_attr.shape[0]/2)))
    # data的属性中存在：
    # test_edge_attr 边测试集embedding向量
    # test_edge_index  边测试集索引
    # train_edge_attr 边训练集embedding向量
    # train_edge_index 边训练集索引
    edge_start, edge_end = create_edge(dataframe)
    # 纵向拼接edge_start和edge_end得到edge_index 并得到对应的edge_attr
    edge_index = torch.tensor([edge_start, edge_end], dtype=int)
    # print(edge_index)
    x = torch.tensor(Node)
    print(x.shape) # 22*12 (10*12+12*12)
    print(edge_attr.shape)
    
    # 报错240*25 -- 36*12 其中25=12+12+1(x_i + x_j + edge_attr)
    # 那么output就是更新之后的节点embedding矩阵
    GraphA = EGraphSage(in_channels=12,out_channels=12,edge_channels=1,
               activation='relu',edge_mode=2,normalize_emb=1,aggr='mean')
    output = GraphA.forward(x = x, edge_attr = edge_attr, edge_index = edge_index)
    print(output)
    print(output.shape)
