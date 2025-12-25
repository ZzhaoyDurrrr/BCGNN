import numpy as np
import torch
import torch.nn.functional as F
import pickle
from torchviz import make_dot
import pandas as pd

from GNN_model import GNNStack
from utils import build_optimizer
from predict_model import MLPNet
from data_process import get_test_MAR_mask_double, get_test_MAR_mask_single, mask_edge, get_known_mask, mask_edge_y
from plot_utils import plot_curve


def get_gnn(data, args):
    model_types = args.model_types.split('_')

    if args.norm_embs:
        norm_embs = [True, ] * len(model_types)
    else:
        norm_embs = [False,] * len(model_types)

    if args.post_hiddens is None:
        post_hiddens = [args.node_dim]
    else:
        post_hiddens = list(map(int, args.post_hiddens.split('_')))
    print('model types:{} normalize embeddings:{} node post hiddens & dim:{}'.format(model_types, norm_embs, post_hiddens))

    # build model
    model = GNNStack(data.num_node_features, data.edge_attr_dim,  # node_input_dim & edge_input_dim
                     args.node_dim, args.edge_dim, args.edge_mode,
                     model_types, args.dropout, args.gnn_activation,
                     args.concat_states, post_hiddens,
                     data.correlation,data.correlation_num,
                     norm_embs, args.aggr, data.ncol, data.nrow)
    print(model)
    return model


def train_gnn_y_crossentropy(data, args, log_path, device):
    # gnn_model
    model = get_gnn(data, args).to(device)

    if args.impute_hiddens == '':
        impute_hiddens = []
    else:  # imput = str 64
        impute_hiddens = list(map(int, args.impute_hiddens.split('_')))

    if args.concat_states:
        input_dim = args.node_dim * len(model.convs) * 2
    else:
        input_dim = args.node_dim * 2

    # impute_model -- Feature impute model
    impute_model = MLPNet(args.node_dim*2, 1,
                          hidden_layer_sizes=impute_hiddens,
                          hidden_activation=args.impute_activation,
                          dropout=args.dropout).to(device)
    
    n_row, n_col = data.nrow,data.ncol

    # predict_model -- label prediction model
    if args.predict_hiddens == '':
        predict_hiddens = []
    else:
        predict_hiddens = list(map(int, args.predict_hiddens.split('_')))
    
    predict_model = MLPNet(n_col, 1,
                           hidden_layer_sizes=predict_hiddens,
                           dropout=args.dropout).to(device)
    

    trainable_parameters = list(model.parameters()) + list(impute_model.parameters())+list(predict_model.parameters())
    
    print("model_trainable_parameters",len(list(model.convs[1].parameters())))
    print("impute_model_trainable_parameters",len(list(impute_model.parameters())))
    print("total trainable_parameters: ", len(trainable_parameters))

    # build optimizer
    scheduler, opt = build_optimizer(args, trainable_parameters)

    # ******************************************** 🌟train🌟 ********************************************
    Train_mse = []
    Train_mse_y = []
    Test_mse_y = []
    Test_l1_y = []
    Lr = []
    x = data.x.clone().detach().to(device)
    y = data.y.clone().detach().to(device)
    edge_index = data.edge_index.clone().detach().to(device)

    # 
    all_train_edge_index = data.train_edge_index.clone().detach().to(device)
    all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
    all_train_labels = data.train_labels.clone().detach().to(device)

    test_input_edge_attr = data.test_input_edge_attr.clone().detach().to(device)
    test_edge_attr = data.test_edge_attr.clone().detach().to(device)

    # Label Preditiction 
    all_train_y_mask = data.train_y_mask.clone().detach().to(device)
    test_y_mask = data.test_y_mask.clone().detach().to(device)

    train_edge_index, train_edge_attr, train_labels = all_train_edge_index, all_train_edge_attr, all_train_labels
    print("train edge num is {}, test edge num is input {}, test edge num = output {}" .format(
        train_edge_attr.shape[0],
        test_input_edge_attr.shape[0], test_edge_attr.shape[0]))

    obj = dict()
    obj['args'] = args
    obj['outputs'] = dict()

    y_origin_top = y
    y_dict = torch.unique(y)
    y = convert_to_fixed_length_vectors(y)
    train_labels = convert_to_fixed_length_vectors(all_train_labels)
    

    predict_model_crossentropy = MLPNet(n_col, y.shape[1],
                                        hidden_layer_sizes=[args.node_dim],
                                        hidden_activation=args.impute_activation,
                                        dropout=args.dropout).to(device)

    for epoch in range(args.epochs):
        model.train()
        impute_model.train()
        predict_model.train()
        
        # *********** 🌟known & unknown🌟 *************
        known_mask = get_known_mask(args.edgedropout, int((train_edge_attr.shape[0]-data.correlation_num)/2))
        known_mask_y = get_known_mask(args.edgedropout_y, int(n_row))
        double_known_mask = torch.cat((known_mask, known_mask), dim=0)
        known_cor_mask = torch.tensor([1] * int(len(data.edge_attr_infeature)/2), dtype=torch.uint8)
        double_known_cor_mask = torch.cat((known_cor_mask, known_cor_mask), dim=0)

        # Merge masks for observed and correlation edges
        known_mask = torch.cat((known_mask, known_cor_mask), dim=0)
        known_mask = known_mask.bool()
        double_known_mask = torch.cat((double_known_mask, double_known_cor_mask), dim=0)
        double_known_mask = double_known_mask.bool()
        # print(double_known_mask.shape)

        known_edge_index, known_edge_attr = mask_edge(train_edge_index, train_edge_attr, double_known_mask, True)
        
        opt.zero_grad() 

        x_embd = model(x, known_edge_attr, known_edge_index)

        pred = impute_model([x_embd[edge_index[0,:int(n_row*n_col)]], x_embd[edge_index[1,:int(n_row*n_col)]]])
        X = torch.reshape(pred,[n_row, n_col]) 
        
        pred_y = predict_model_crossentropy(X)
        softmaxed_pred_y = F.softmax(pred_y, dim=1)

        train_known_y = np.logical_and(all_train_y_mask.detach().cpu().numpy(),known_mask_y.detach().cpu().numpy())
        softmaxed_pred_y = softmaxed_pred_y[train_known_y]
        # pred_x = pred_x[train_edge_mask.reshape(n_row,n_col)]
        
        y_label = y[train_known_y,:].to('cuda')
        y_origin = y_origin_top[train_known_y].to('cuda')
        train_labels = train_labels[:int((train_edge_attr.shape[0]-data.correlation_num)/2)]
        
        # Impute complete data matrix X        
        # X is the data matrix predicted 
        # Grape use all features to predict Label Y
        # If We could use the embedding of observation node to predict Label Y
        
        loss_y = F.cross_entropy(softmaxed_pred_y, y_label)

        _, predicted_classes = torch.max(softmaxed_pred_y, dim=1)
        predicted_classes_value = y_dict[predicted_classes]
        loss_y_mse = F.mse_loss(predicted_classes_value,y_origin)
        
        loss = loss_y 
        loss.backward() 
        opt.step() 

        if scheduler is not None:
            scheduler.step(epoch)
        for param_group in opt.param_groups:
            Lr.append(param_group['lr'])

        model.eval()
        impute_model.eval()

        with torch.no_grad():
            
            x_embd = model(x, train_edge_attr, train_edge_index)
           
            pred = impute_model([x_embd[edge_index[0,:int(n_row*n_col)]], x_embd[edge_index[1,:int(n_row*n_col)]]])
            X = torch.reshape(pred,[n_row, n_col]) 
            
            pred_y = predict_model_crossentropy(X)
            softmaxed_pred_y = F.softmax(pred_y, dim=1)

            softmaxed_pred_y = softmaxed_pred_y[test_y_mask]
            y_label = y.to('cuda')[test_y_mask,:]
            y_origin = y_origin_top[test_y_mask].to('cuda')

            _, predicted_classes = torch.max(softmaxed_pred_y, dim=1)
            predicted_classes_value = y_dict[predicted_classes]

            mse_y = F.mse_loss(predicted_classes_value,y_origin)
            test_mse_y = mse_y.item()

            l1_y = F.l1_loss(predicted_classes_value,y_origin)
            test_l1_y = l1_y.item()

            if args.mode == 'debug':
                torch.save(model, log_path + 'model_{}.pt'.format(epoch))
                torch.save(impute_model, log_path + 'impute_model_{}.pt'.format(epoch))
            Train_mse.append(loss.item())
            
            Train_mse_y.append(loss_y_mse.item())
            Test_mse_y.append(test_mse_y)
            Test_l1_y.append(test_l1_y)

            print('epoch: ', epoch)
            print('loss: ', loss.item()) 
            print('loss_y',loss_y_mse.item())
            print('test mse y: ', test_mse_y)
            print('test l1 y: ', test_l1_y)

    obj['curves'] = dict()
    obj['curves']['train_loss'] = Train_mse_y
    obj['test_curves'] = dict()
    obj['test_curves']['test_mse'] = Test_mse_y
    obj['test_L1curves'] = dict()
    obj['test_L1curves']['test_mse'] = Test_l1_y

    pickle.dump(obj, open(log_path + 'result.pkl', "wb"))

    if args.save_model:
        torch.save(model, log_path + 'model.pt')
        torch.save(impute_model, log_path + 'impute_model.pt')

    plot_curve(obj['curves'], log_path + 'curves.png', keys=None,
               clip=True, label_min=True, label_end=True)
    plot_curve(obj['test_curves'], log_path + 'Test_curves.png', keys=None,
               clip=True, label_min=True, label_end=True)
    plot_curve(obj['test_L1curves'], log_path + 'Test_L1curves.png', keys=None,
               clip=True, label_min=True, label_end=True)


def create_edge(nrow,ncol):
    n_row, n_col = nrow,ncol
    edge_start = []
    edge_end = []
    edge_start = [n_row+n_col-1]*n_row
    edge_end = list(range(n_row))
    return (edge_start, edge_end)

def convert_to_fixed_length_vectors(y):
    unique_values = torch.unique(y)
    vector_length = len(unique_values)
    value_to_index = {value.item(): idx for idx, value in enumerate(unique_values)}
    result_vectors = torch.zeros((len(y), vector_length))
    for i, value in enumerate(y):
        index = value_to_index[value.item()]
        result_vectors[i, index] = 1
    return result_vectors

def index_to_original_label(i, y):
    unique_values = torch.unique(y)
    if i < 0 or i >= len(unique_values):
        raise ValueError("Out of bound")

    return unique_values[i].item()

