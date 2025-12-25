import torch
from torch_geometric.nn.conv import MessagePassing
import torch.nn as nn
import torch.nn.functional as F
from utils import get_activation
import numpy as np
import pandas as pd

class UBCGNN(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_channels, activation, normalize_emb, aggr, correlation_num, dropout, feature_num, observation_num):
        super(UBCGNN, self).__init__(aggr=aggr)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_channels = edge_channels
        self.normalize_emb = normalize_emb
        self.correlation_num = correlation_num
        self.feature_num = feature_num
        self.observation_num = observation_num

        self.message_lin = nn.Linear(2 * in_channels + edge_channels, out_channels)
        self.update_lin = nn.Linear(in_channels + out_channels, out_channels)
        self.message_cor_lin = nn.Linear(2 * in_channels + edge_channels, out_channels)
        self.attention_list = Modulecreate(in_channels,out_channels,feature_num)
        
        self.power = nn.Parameter(torch.full((correlation_num, 1), 1.0))

        self.attentionvector = []
        self.attentionsource = []
        self.attentiontarget = []
        self.temp_softmax_lin = AutoEncoder(2 * in_channels,int(out_channels/2),out_channels)

        self.message_activation = get_activation(activation)
        self.update_activation = get_activation(activation)
        self.attention_activation = torch.nn.LeakyReLU(negative_slope=0.01, inplace=False)

    def forward(self, x, edge_attr, edge_index):
        num_nodes = x.size(0)
        # propagate - message(),aggregate(),update()
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=(num_nodes, num_nodes))
        return out

    # message passing 
    
    def message(self, x_i, x_j, edge_attr, edge_index, size):
        correlation_num = self.correlation_num
        feature_num = self.feature_num
        observation_num = self.observation_num
        x_i_not_cor = x_i[:-correlation_num,:]
        x_i_cor = x_i[-correlation_num:,:]
        x_j_not_cor = x_j[:-correlation_num,:]
        x_j_cor = x_j[-correlation_num:,:]
        edge_attr_not_cor = edge_attr[:-correlation_num,:]
        edge_attr_cor = edge_attr[-correlation_num:,]
        m_j_not_cor = torch.cat((x_j_not_cor, edge_attr_not_cor, x_i_not_cor), dim=-1)

        cor_index = edge_index[:,-correlation_num:]
        cor_index = cor_index - observation_num
        attention_output = torch.zeros((correlation_num,self.out_channels)).to('cuda')

        start = 0
        for i in range(feature_num):
            source = cor_index[0][start]
            veccat = torch.cat((x_i_cor[start:start+feature_num-1,:],x_j_cor[start:start+feature_num-1,:]),dim=-1)
            attention_temp = self.attention_list.attention[source](veccat)
            attention_temp = torch.nn.functional.softmax(attention_temp,dim=1)
            attention_output[start:start+feature_num-1] = attention_temp
            start = start + feature_num - 1

        soft_max_score = attention_output
        m_j_cor = torch.mul(soft_max_score, x_j_cor)
        m_j_cor = torch.mul(edge_attr_cor[:,0].reshape(-1, 1), m_j_cor)
        m_j_cor = torch.mul(self.power * 64, m_j_cor)
        m_j_not_cor = self.message_activation(self.message_lin(m_j_not_cor))

        temp = edge_index[:,-correlation_num:]
        self.attentionvector = (torch.mul(soft_max_score,self.power)).clone().detach().cpu()
        self.attentionsource = temp.clone().detach().cpu()
        self.attentiontarget = temp
        m_j = torch.cat((m_j_not_cor,m_j_cor),dim=0)
        return m_j

    def update(self, aggr_out, x):
        if self.normalize_emb:
            aggr_out = F.normalize(aggr_out, p=2, dim=-1)
        aggr_out = self.update_activation(self.update_lin(torch.cat((aggr_out, x), dim=-1)))
        
        return aggr_out
    
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.linear = nn.Linear(input_dim, hidden_dim)
    
    def forward(self, x):
        return self.linear(x)

class Decoder(nn.Module):
    def __init__(self, hidden_dim, output_dim):
        super(Decoder, self).__init__()
        self.linear = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        return self.linear(x)

class AutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(AutoEncoder, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dim)
        self.decoder = Decoder(hidden_dim, output_dim)
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
    

class Modulecreate(nn.Module):
    def __init__(self,in_channels,out_channels,feature_num):
        super(Modulecreate, self).__init__()
        self.attention = nn.ModuleList([nn.Sequential(nn.Linear(2*in_channels, out_channels)) for i in range(feature_num)])
        self.dropout = nn.Dropout(p = 0.3)

    def forward(self, x):
        for layer in self.attention:
            out = layer(x)
            out = self.dropout(out)
        return out