import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# self-model
from models.edgeGSAGE import edgeGSAGE
from models.edgeGCN_MP import edgeGCN
from models.edgeGAT_MP import edgeGAT
from models.UBCGNN import UBCGNN
from models.UBCGNNshare import UBCGNNshare
def get_activation(activation):
    if activation == 'relu':
        return torch.nn.ReLU()
    elif activation == 'prelu':
        return torch.nn.PReLU()
    elif activation == 'tanh':
        return torch.nn.Tanh()
    elif (activation is None) or (activation == 'none'):
        return torch.nn.Identity()
    else:
        raise NotImplementedError

def build_optimizer(args, params):
    weight_decay = args.weight_decay
    filter_fn = filter(lambda p: p.requires_grad, params)
    if args.opt == 'adam': 
        optimizer = optim.Adam(filter_fn, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == 'sgd':
        optimizer = optim.SGD(filter_fn, lr=args.lr, momentum=0.95, weight_decay=weight_decay)
    elif args.opt == 'rmsprop':
        optimizer = optim.RMSprop(filter_fn, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == 'adagrad':
        optimizer = optim.Adagrad(filter_fn, lr=args.lr, weight_decay=weight_decay)
    if args.opt_scheduler == 'none':
        return None, optimizer
    elif args.opt_scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.opt_decay_step, gamma=args.opt_decay_rate)
    elif args.opt_scheduler == 'cos':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    return scheduler, optimizer

class objectview(object):
    def __init__(self, d):
        self.__dict__ = d


class GNNStack(torch.nn.Module):
    def __init__(self,
                 node_input_dim, edge_input_dim,
                 node_dim, edge_dim, edge_mode,
                 model_types, dropout, activation,
                 concat_states, node_post_mlp_hiddens,
                 correlation,correlation_num,
                 normalize_embs, aggr,feature_num,observation_num
                 ):

        super(GNNStack, self).__init__()
        self.dropout = dropout
        self.activation = activation
        self.concat_states = concat_states
        self.model_types = model_types
        self.correlation = correlation
        self.correlation_num = correlation_num
        self.edge_dim = edge_dim
        self.node_input_dim = node_input_dim

        self.gnn_layer_num = len(model_types)  # default: 3 layers, more layers lead to overfitting

        # convs 
        self.convs = self.build_convs(node_dim, edge_input_dim,
                                    node_dim, edge_dim, edge_mode,
                                    model_types, normalize_embs, activation, aggr, dropout, feature_num,observation_num)
        # post node update
        # if concat_state is False, the update of node embedding only employ the embedding of current layer
        if concat_states:   
            self.node_post_mlp = self.build_node_post_mlp(int(node_dim*len(model_types)), 
                                                          int(node_dim*len(model_types)), 
                                                          node_post_mlp_hiddens, dropout, activation)
        else: # concat_state is False
            self.node_post_mlp = self.build_node_post_mlp(node_dim, node_dim, 
                                                          node_post_mlp_hiddens, dropout, activation)

        
        self.edge_update_mlps = self.build_edge_update_mlps(node_dim, edge_input_dim, 
                                                            edge_dim, self.gnn_layer_num, dropout,activation)

    def build_node_post_mlp(self, input_dim, output_dim, hidden_dims, dropout, activation):
        if 0 in hidden_dims:
            return get_activation('none')
        else:
            layers = []
            for hidden_dim in hidden_dims:
                layer = nn.Sequential(
                            nn.Linear(input_dim, hidden_dim),
                            get_activation(activation),
                            nn.Dropout(dropout),
                            )
                layers.append(layer)
                input_dim = hidden_dim
            layer = nn.Linear(input_dim, output_dim)  
            layers.append(layer)
            return nn.Sequential(*layers)


    def build_convs(self, node_input_dim, edge_input_dim,
                     node_dim, edge_dim, edge_mode,
                     model_types, normalize_embs, activation, aggr, dropout,feature_num,observation_num):
        convs = nn.ModuleList()
        conv = self.build_conv_model(model_types[0],node_input_dim, node_dim,
                                    edge_input_dim, edge_mode, normalize_embs[0], activation, aggr, dropout, feature_num, observation_num)
        convs.append(conv)
        # call node_input_dim only in the first layer 
        for l in range(1,len(model_types)):
            conv = self.build_conv_model(model_types[l],node_dim, node_dim,
                                    edge_dim, edge_mode, normalize_embs[l], activation, aggr, dropout, feature_num, observation_num)
            convs.append(conv)
        return convs
    
    def build_conv_model(self, model_type, node_in_dim, node_out_dim, edge_dim, edge_mode, normalize_emb, activation, aggr, dropout, feature_num,observation_num):
        # print(model_type)

        if model_type == 'edgeGSAGE':
            return edgeGSAGE(node_in_dim, node_out_dim, edge_dim, activation, normalize_emb, aggr)
        elif model_type == 'edgeGCN':
            return edgeGCN(node_in_dim,node_out_dim, edge_dim, aggr, activation,normalize_emb)
        elif model_type == 'edgeGAT':
            return edgeGAT(node_in_dim,node_out_dim, edge_dim, aggr, activation,self.correlation_num,normalize_emb)
        elif model_type == 'UBCGNN':
            return UBCGNN(node_in_dim, node_out_dim, edge_dim, activation, normalize_emb, aggr, self.correlation_num, dropout, feature_num, observation_num)
        elif model_type == 'UBCGNNshare':
            return UBCGNNshare(node_in_dim, node_out_dim, edge_dim, activation, normalize_emb, aggr, self.correlation_num, dropout, feature_num, observation_num)
        
    def build_edge_update_mlps(self, node_dim, edge_input_dim, edge_dim, gnn_layer_num, dropout, activation):
        edge_update_mlps = nn.ModuleList()
        edge_update_mlp = nn.Sequential(
                nn.Linear(node_dim + node_dim + edge_input_dim, edge_dim),
                get_activation(activation),
                )
        edge_update_mlps.append(edge_update_mlp)
        for l in range(1,gnn_layer_num):
            edge_update_mlp = nn.Sequential(
                nn.Linear(node_dim + node_dim + edge_dim, edge_dim),
                get_activation(activation),
                )
            edge_update_mlps.append(edge_update_mlp)
        return edge_update_mlps

    def update_edge_attr(self, x, edge_attr, edge_index, mlp):
        correlation = self.correlation
        correlation_num = self.correlation_num
        edge_dim = self.edge_dim
        if correlation_num != 0:
            edge_index_except_cor = edge_index[:,:-correlation_num]
            edge_attr_except_cor = edge_attr[:-correlation_num,:]
            edge_in_features = edge_attr[-correlation_num:,0]
        elif correlation_num == 0:
            edge_index_except_cor = edge_index
            edge_attr_except_cor = edge_attr
            edge_in_features = torch.tensor([]).to('cuda')
        x_i = x[edge_index_except_cor[0],:]
        x_j = x[edge_index_except_cor[1],:]
        edge_attr_no_cor = mlp(torch.cat((x_i, x_j, edge_attr_except_cor),dim=-1))
        edge_attr_cor = edge_in_features.repeat(edge_dim,1).T
        edge_attr = torch.cat((edge_attr_no_cor,edge_attr_cor),dim=0)
        return edge_attr
    
    def update_edge_attr_nocorrelation(self, x, edge_attr, edge_index, mlp):
        x_i = x[edge_index[0],:]
        x_j = x[edge_index[1],:]
        edge_attr = mlp(torch.cat((x_i, x_j, edge_attr),dim=-1))
        return edge_attr

    def forward(self, x, edge_attr, edge_index):
        if self.concat_states:
            concat_x = []
        for l,(conv_name,conv) in enumerate(zip(self.model_types,self.convs)):
            x = conv(x, edge_attr, edge_index)
            if self.concat_states:
                concat_x.append(x)
            edge_attr = self.update_edge_attr(x, edge_attr, edge_index, self.edge_update_mlps[l])
        if self.concat_states:
            x = torch.cat(concat_x, 1)
        x = self.node_post_mlp(x)
        return x

    def check_input(self, xs, edge_attr, edge_index):
        Os = {}
        for indx in range(128):
            i=edge_index[0,indx].detach().numpy()
            j=edge_index[1,indx].detach().numpy()
            xi=xs[i].detach().numpy()
            xj=list(xs[j].detach().numpy())
            eij=list(edge_attr[indx].detach().numpy())
            if str(i) not in Os.keys():
                Os[str(i)] = {'x_j':[],'e_ij':[]}
            Os[str(i)]['x_i'] = xi
            Os[str(i)]['x_j'] += xj
            Os[str(i)]['e_ij'] += eij

        import matplotlib.pyplot as plt
        plt.figure()
        plt.subplot(1,3,1)
        for i in Os.keys():
            plt.plot(Os[str(i)]['x_i'],label=str(i))
            plt.title('x_i')
        plt.legend()
        plt.subplot(1,3,2)
        for i in Os.keys():
            plt.plot(Os[str(i)]['e_ij'],label=str(i))
            plt.title('e_ij')
        plt.legend()
        plt.subplot(1,3,3)
        for i in Os.keys():
            plt.plot(Os[str(i)]['x_j'],label=str(i))
            plt.title('x_j')
        plt.legend()
        plt.show()
