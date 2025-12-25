import numpy as np
import torch
import torch.nn.functional as F
import pickle
from torchviz import make_dot
import pandas as pd
import os
import time

from GNN_model import GNNStack
from utils import build_optimizer
from predict_model import MLPNet
from data_process import get_test_MAR_mask_double, get_test_MAR_mask_single, mask_edge,get_known_mask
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


def train_gnn(data, args, log_path, device):
    # get the chosen model
    model = get_gnn(data, args).to(device)

    # impute linear layer setting
    if args.impute_hiddens == '':
        impute_hiddens = []
    else:  
        impute_hiddens = list(map(int, args.impute_hiddens.split('_')))

    # when conducting
    if args.concat_states:
        input_dim = args.node_dim * len(model.convs) * 2
    else:
        input_dim = args.node_dim * 2 

    # if use cross_entropy here
    if hasattr(args, 'ce_loss') and args.ce_loss:
        output_dim = len(data.class_values)
    else:
        output_dim = 1
         
    impute_model = MLPNet(input_dim, output_dim,
                          hidden_layer_sizes=impute_hiddens,
                          hidden_activation=args.impute_activation,
                          dropout=args.dropout).to(device)

    # output the trainable parameters here
    trainable_parameters = list(model.parameters()) + list(impute_model.parameters())
    
    print("model_trainable_parameters",len(list(model.convs[1].parameters())))
    print("impute_model_trainable_parameters",len(list(impute_model.parameters())))
    print("total trainable_parameters: ", len(trainable_parameters))

    # build optimizer
    scheduler, opt = build_optimizer(args, trainable_parameters)

    # ******************************************** 🌟train🌟 ********************************************
    Train_mse = []
    Test_mse = []
    Test_l1 = []
    Lr = []
    x = data.x.clone().detach().to(device)

    # 数据导入
    all_train_edge_index = data.train_edge_index.clone().detach().to(device)
    all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
    all_train_labels = data.train_labels.clone().detach().to(device)
    
    # 测试集中需要前递 前递就需要边的信息 
    test_input_edge_index = data.test_input_index.clone().detach().to(device)
    test_input_edge_attr = data.test_input_edge_attr.clone().detach().to(device)

    # 测试集中的目标edge
    test_edge_index = data.test_edge_index.clone().detach().to(device)
    test_edge_attr = data.test_edge_attr.clone().detach().to(device)
    test_labels = data.test_labels.clone().detach().to(device)

    if hasattr(data, 'class_values'):
        class_values = data.class_values.clone().detach().to(device)

    train_edge_index, train_edge_attr, train_labels = all_train_edge_index, all_train_edge_attr, all_train_labels
    print("train edge num is {}, test edge num is input {}, test edge num = output {}" .format(
        train_edge_attr.shape[0],
        test_input_edge_attr.shape[0], test_edge_attr.shape[0]))

    obj = dict()
    obj['args'] = args
    obj['outputs'] = dict()

    for epoch in range(args.epochs):
        time1 = time.time()
        model.train()
        impute_model.train()
        
        known_mask = get_known_mask(args.edgedropout, int((train_edge_attr.shape[0]-data.correlation_num)/2))
        double_known_mask = torch.cat((known_mask, known_mask), dim=0)
        
        # DropEdge in the complete directed graph

        # known_cor_mask = torch.tensor([1] * int(len(data.edge_attr_infeature)/2), dtype=torch.uint8)
        known_cor_mask = get_known_mask(args.edgedropout,int(len(data.edge_attr_infeature)/2))
        correlation_masked = known_cor_mask.numel() - known_cor_mask.sum()
        double_known_cor_mask = torch.cat((known_cor_mask, known_cor_mask), dim=0)

        # the different direction of edges
        known_mask = torch.cat((known_mask,known_cor_mask), dim=0)
        known_mask = known_mask.bool()
        double_known_mask = torch.cat((double_known_mask, double_known_cor_mask), dim=0)
        double_known_mask = double_known_mask.bool()
        
        # need to employ the unmasked edges as input and utilize the masked edges to impute loss
        known_edge_index, known_edge_attr = mask_edge(train_edge_index, train_edge_attr, double_known_mask, True)
        unknown_edge_index, unknown_edge_attr = mask_edge(train_edge_index, train_edge_attr, ~double_known_mask, True)
        
        opt.zero_grad() 

        # if you need to record the attention weight vector in different stage of training
        if epoch == 0 and args.correlation == 1 and args.record == 1:
            x_embd = model(x, known_edge_attr, known_edge_index)
            attention = model.convs[2].attentionvector
            attentionsource = model.convs[2].attentionsource
            correlation = model.convs[2].correlation_num
            for i in range(correlation):
                filepath0 = './Attentionrecord/output_{}_{}_0'.format(args.data,args.miss_type)
                if not os.path.exists(filepath0):
                    os.makedirs(filepath0)
                filepath = './Attentionrecord/output_{}_{}_0/_{}_to_{}.xlsx'.format(args.data,args.miss_type,attentionsource[0,i],attentionsource[1,i])
                output = np.array(attention)
                target_vec = pd.DataFrame(output[i,:])
                target_vec.to_excel(filepath,index=False)
        elif epoch == args.epochs/4-1 and args.correlation == 1 and args.record == 1:
            x_embd = model(x, known_edge_attr, known_edge_index)
            attention = model.convs[2].attentionvector
            attentionsource = model.convs[2].attentionsource
            correlation = model.convs[2].correlation_num
            for i in range(correlation):
                filepath0 = './Attentionrecord/output_{}_{}_5000'.format(args.data,args.miss_type)
                if not os.path.exists(filepath0):
                    os.makedirs(filepath0)
                filepath = './Attentionrecord/output_{}_{}_5000/_{}_to_{}.xlsx'.format(args.data,args.miss_type,attentionsource[0,i],attentionsource[1,i])
                output = np.array(attention)
                target_vec = pd.DataFrame(output[i,:])
                target_vec.to_excel(filepath,index=False)
        elif epoch == args.epochs/2-1 and args.correlation == 1 and args.record == 1:
            x_embd = model(x, known_edge_attr, known_edge_index)
            attention = model.convs[2].attentionvector
            attentionsource = model.convs[2].attentionsource
            correlation = model.convs[2].correlation_num
            for i in range(correlation):
                filepath0 = './Attentionrecord/output_{}_{}_10000'.format(args.data,args.miss_type)
                if not os.path.exists(filepath0):
                    os.makedirs(filepath0)
                filepath = './Attentionrecord/output_{}_{}_10000/_{}_to_{}.xlsx'.format(args.data,args.miss_type,attentionsource[0,i],attentionsource[1,i])
                output = np.array(attention)
                target_vec = pd.DataFrame(output[i,:])
                target_vec.to_excel(filepath,index=False)
        elif epoch == 3*args.epochs/4-1 and args.correlation == 1 and args.record == 1:
            x_embd = model(x, known_edge_attr, known_edge_index)
            attention = model.convs[2].attentionvector
            attentionsource = model.convs[2].attentionsource
            correlation = model.convs[2].correlation_num
            for i in range(correlation):
                filepath0 = './Attentionrecord/output_{}_{}_15000'.format(args.data,args.miss_type)
                if not os.path.exists(filepath0):
                    os.makedirs(filepath0)
                filepath = './Attentionrecord/output_{}_{}_15000/_{}_to_{}.xlsx'.format(args.data,args.miss_type,attentionsource[0,i],attentionsource[1,i])
                output = np.array(attention)
                target_vec = pd.DataFrame(output[i,:])
                target_vec.to_excel(filepath,index=False)
        elif epoch == args.epochs-1 and args.correlation == 1 and args.record == 1:
            x_embd = model(x, known_edge_attr, known_edge_index)
            attention = model.convs[2].attentionvector
            attentionsource = model.convs[2].attentionsource
            correlation = model.convs[2].correlation_num
            for i in range(correlation):
                filepath0 = './Attentionrecord/output_{}_{}_19999'.format(args.data,args.miss_type)
                if not os.path.exists(filepath0):
                    os.makedirs(filepath0)
                filepath = './Attentionrecord/output_{}_{}_19999/_{}_to_{}.xlsx'.format(args.data,args.miss_type,attentionsource[0,i],attentionsource[1,i])
                output = np.array(attention)
                target_vec = pd.DataFrame(output[i,:])
                target_vec.to_excel(filepath,index=False)
        # if there is no need for record, just conduct forward passing
        else:
            x_embd = model(x, known_edge_attr, known_edge_index)

        if epoch == args.epochs-1:
            if args.correlation == 1:
                temp = 'Attention'
            elif args.correlation == 0:
                temp = 'No_Attention'
            feature_num = data.ncol
            matrix_feature = x_embd[-feature_num:,:]
            matrix_observation = x_embd[:-feature_num,:]
            output_feature = torch.log2(torch.det(torch.eye(matrix_feature.shape[1]).to(device)+torch.matmul(matrix_feature.T,matrix_feature)))
            output_observation = torch.log2(torch.det(torch.eye(matrix_observation.shape[1]).to(device)+torch.matmul(matrix_observation.T,matrix_observation)))
            
            epsilon = matrix_feature.shape[0]/matrix_feature.shape[1]
            output_feature = torch.log2(torch.det(torch.eye(matrix_feature.shape[0]).to(device)+
                                                  matrix_feature.shape[0]/(epsilon*matrix_feature.shape[1])*torch.matmul(matrix_feature,matrix_feature.T)))
            epsilon = matrix_observation.shape[0]/matrix_observation.shape[1]
            output_observation = torch.log2(torch.det(torch.eye(matrix_observation.shape[0]).to(device)+
                                                      matrix_observation.shape[0]/(epsilon*matrix_observation.shape[1])*torch.matmul(matrix_observation,matrix_observation.T)))
            
            output = [output_feature.clone().detach().cpu(),output_observation.clone().detach().cpu()]
            filepath = './Eembedding_bit/{}_{}_{}.xlsx'.format(args.data,args.miss_type,temp)
            print(output)
            pd.DataFrame(output).to_excel(filepath,index=False)

        # default: train_pred_part=0
        # could choose to predict all edges or those edges being masked when training
        if args.train_pred_part == 1:
            pred = impute_model([x_embd[unknown_edge_index[0]], x_embd[unknown_edge_index[1]]])
        else:
            pred = impute_model([x_embd[train_edge_index[0]],x_embd[train_edge_index[1]]])

        # default: train_pred_part=0
        # because we only need to predict the edges being masked 
        if args.train_pred_part == 1:
            pred_train = pred[:int(unknown_edge_attr.shape[0]/2), 0]
            train_labels = train_labels[:int((train_edge_attr.shape[0]-data.correlation_num)/2)]
        else:
            pred_train = pred[:int(unknown_edge_attr.shape[0]/2), 0]
            pred_train = pred[:int((train_edge_attr.shape[0]-data.correlation_num)/2), 0]
            train_labels = train_labels[:int((train_edge_attr.shape[0]-data.correlation_num)/2)]
        
        # Loss on those edges unmasked is 0
        # default --loss_mode = 1
        if args.loss_mode == 1:
            have_known_mask = known_mask[:int((train_edge_attr.shape[0]-data.correlation_num)/2)]
            pred_train[have_known_mask] = train_labels[have_known_mask]
        elif args.loss_mode == 2:
            have_known_mask = known_mask[:int((train_edge_attr.shape[0]-correlation_masked*2)/2)]
            pred_train[have_known_mask] = train_labels[have_known_mask]

        label_train = train_labels
        
        if hasattr(args,'ce_loss') and args.ce_loss:
            loss = F.cross_entropy(pred_train,train_labels)

        loss = F.mse_loss(pred_train, label_train)
        loss_train = loss

        feedforwardend = time.time()
        loss.backward() 
        opt.step() 
        train_loss = loss_train.item()
        if scheduler is not None:
            scheduler.step(epoch)
        for param_group in opt.param_groups:
            Lr.append(param_group['lr'])

        model.eval()
        impute_model.eval()

        # Test
        with torch.no_grad(): 
            
            x_embd = model(x, train_edge_attr, train_edge_index)
            pred = impute_model([x_embd[test_edge_index[0], :], x_embd[test_edge_index[1], :]])  #
           
            # default: mse -> no 'ce_loss' and 'args.ce_loss'
            # if crossentropy is needed, you need to adjust the code appropriately to accommodate the dimensions
            if hasattr(args, 'ce_loss') and args.ce_loss:
                pred_test = class_values[pred[:int(test_edge_attr.shape[0] / 2)].max(1)[1]]
                label_test = class_values[test_labels]
            else:
                pred_test = pred[:int(test_edge_attr.shape[0]/2), 0]
                label_test = test_labels  # true label

            mse = F.mse_loss(pred_test, label_test)
            test_mse = mse.item()
            l1 = F.l1_loss(pred_test, label_test)
            test_l1 = l1.item()

            if args.mode == 'debug':
                torch.save(model, log_path + 'model_{}.pt'.format(epoch))
                torch.save(impute_model, log_path + 'impute_model_{}.pt'.format(epoch))
            Train_mse.append(train_loss)
            Test_mse.append(test_mse)
            Test_l1.append(test_l1)
            print('epoch: ', epoch)
            print('loss: ', train_loss) 
            print('test mse: ', test_mse)
            print('test l1: ', test_l1)

    pred_train = pred_train.detach().cpu().numpy()
    label_train = label_train.detach().cpu().numpy()
    pred_test = pred_test.detach().cpu().numpy()
    label_test = label_test.detach().cpu().numpy()

    obj['curves'] = dict()
    obj['curves']['train_loss'] = Train_mse
    obj['test_curves'] = dict()
    obj['test_curves']['test_mse'] = Test_mse
    obj['test_L1curves'] = dict()
    obj['test_L1curves']['test_mae'] = Test_l1

    obj['outputs']['final_pred_train'] = pred_train
    obj['outputs']['label_train'] = label_train
    obj['outputs']['final_pred_test'] = pred_test
    obj['outputs']['label_test'] = label_test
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


