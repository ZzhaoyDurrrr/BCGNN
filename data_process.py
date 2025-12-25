import argparse
import subprocess
import pandas as pd
import os.path as osp
import inspect
from torch_geometric.data import Data
from sklearn import preprocessing
import statsmodels.api as sm
import torch
import numpy as np

import sys

sys.path.append("..")

def load_data(args):
    data_path = osp.dirname(osp.abspath(inspect.getfile(inspect.currentframe())))
    df_np = np.loadtxt(data_path + '/data/{}.txt'.format(args.data))
    df_x = pd.DataFrame(df_np[:,:-1]) # except the label column in feature imputing
    min_max_scaler = preprocessing.MinMaxScaler()
    x_scaled = min_max_scaler.fit_transform(df_x)
    df_x = pd.DataFrame(x_scaled)
    n_row = np.array(df_x).shape[0]
    n_col = np.array(df_x).shape[1]
    df_y = pd.DataFrame(df_np[:,-1]) # the label column
    
    if args.correlation == 1:
        if args.miss_type == 'MCAR':
            mask_temp = mcar_mask(args.known,n_row,n_col)
            df_xx = torch.tensor(np.array(df_x)).detach()
            df_xx[~mask_temp] = np.nan
            df_xx = np.array(df_xx)
        elif args.miss_type == 'MAR':
            if n_col % 2 == 1:
                if args.mar_mode == 1:
                    mask_temp = mar_mask_single(args.known,n_row,n_col,np.array(df_x))
                elif args.mar_mode == 2:
                    mask_temp = mar_mask_single_I(args.known,n_row,n_col,np.array(df_x))
            elif n_col % 2 == 0:
                if args.mar_mode == 1:
                    mask_temp = mar_mask_double(args.known,n_row,n_col,np.array(df_x))
                elif args.mar_mode == 2:
                    mask_temp = mar_mask_double_I(args.known,n_row,n_col,np.array(df_x))
            df_xx = torch.tensor(np.array(df_x)).detach()
            df_xx[~mask_temp] = np.nan
            df_xx = np.array(df_xx)
        elif args.miss_type == 'MNAR':
            if n_col % 2 == 1:
                if args.mnar_mode == 1:
                    mask_temp = mnar_mask_single(args.known,n_row,n_col,np.array(df_x))
                elif args.mnar_mode == 2:
                    mask_temp = mnar_mask_single_I(args.known,n_row,n_col,np.array(df_x))
            elif n_col % 2 == 0:
                if args.mnar_mode == 1:
                    mask_temp = mnar_mask_double(args.known,n_row,n_col,np.array(df_x))
                elif args.mnar_mode == 2:
                    mask_temp = mnar_mask_double_I(args.known,n_row,n_col,np.array(df_x))
            df_xx = torch.tensor(np.array(df_x)).detach()
            df_xx[~mask_temp] = np.nan
            df_xx = np.array(df_xx)

        df_xx = generatecoefficient_Spearman(df_xx)        
        df_cor = pd.DataFrame(df_xx)
    
    # if spearman is regarded as prior information, you could directly estimate them from complete data
    elif args.correlation == 2:
        df_cor = df_x.corr(method='{}'.format(args.cor_method), min_periods=1)
        df_cor = pd.DataFrame(df_cor)
    else:
        df_cor = pd.DataFrame([])
    nrow, ncol = df_x.shape
    data = get_data(df_x, df_y, df_cor, nrow, ncol, args)
    return data

def get_data(df_x, df_y, df_cor, nrow, ncol, args):
    if len(df_y.shape) == 1:
        df_y = df_y.to_numpy()
    elif len(df_y.shape) == 2:
        df_y = df_y[0].to_numpy()

    x = df_x.values
    min_max_scaler = preprocessing.MinMaxScaler()
    x_scaled = min_max_scaler.fit_transform(x)
    df_x = pd.DataFrame(x_scaled)

    edge_start_init, edge_end_init = create_edge(df_x)

    if args.correlation == 1:
        if args.new == 1:
            edge_start_infeature, edge_end_infeature = create_edge_infeature_new(df_x)
        else:
            edge_start_infeature, edge_end_infeature = create_edge_infeature(df_x)

    else:
        edge_start_infeature = []
        edge_end_infeature = []

    edge_start = edge_start_init + edge_start_infeature
    edge_end = edge_end_init + edge_end_infeature

    edge_index = torch.tensor([edge_start, edge_end], dtype=int)
    edge_attr_init = create_edge_attr(df_x)

    # if correlation == 1 add edge among feature nodes
    if args.correlation == 1:
        if args.new == 1:
            edge_attr_infeature = create_edge_attr_infeature_new(df_cor)
        elif args.new == 2:
            edge_attr_infeature = create_edge_attr_infeature_new(df_cor)
        else:
            edge_attr_infeature = create_edge_attr_infeature(df_cor)
    else:
        edge_attr_infeature = []

    edge_attr = edge_attr_init + edge_attr_infeature
    edge_attr_init = torch.tensor(edge_attr_init, dtype=torch.float)
    edge_attr_infeature = torch.tensor(edge_attr_infeature, dtype=torch.float)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    # Check if amount of edges in edge_index is correspond with amount in edge_attr
    assert (edge_index.shape[1] == edge_attr.shape[0]) 

    # Create node,default:one hot vector for feature node & [1,1,...1] vector for observation node
    node_init = create_node(df_x, args.node_mode, args.node_dim)
    x = torch.tensor(node_init, dtype=torch.float)
    y = torch.tensor(np.array(df_y), dtype=torch.float)

    # Train & Test
    ntrain = int(nrow * args.train_prob)
    ntest = int(nrow - ntrain)
    
    # Simulation data missing mechanism
    if args.miss_type == 'MCAR':
        train_edge_mask,test_input_mask = get_test_MCAR_mask(args.known, nrow, ncol)
    elif args.miss_type == 'MAR':
        if ncol % 2 == 1:
            if args.mar_mode == 1:
                train_edge_mask,test_input_mask = get_test_MAR_mask_single(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
            elif args.mar_mode == 2:
                train_edge_mask,test_input_mask = get_test_MAR_mask_single_I(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
        else:
            if args.mar_mode == 1:
                train_edge_mask,test_input_mask = get_test_MAR_mask_double(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
            elif args.mar_mode == 2:
                train_edge_mask,test_input_mask = get_test_MAR_mask_double_I(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
        
    elif args.miss_type == 'MNAR':
        if ncol % 2 == 1:
            if args.mar_mode == 1:
                train_edge_mask,test_input_mask = get_test_MNAR_mask_single(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
            elif args.mar_mode == 2:
                train_edge_mask,test_input_mask = get_test_MNAR_mask_single_I(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
        else:
            if args.mar_mode == 1:
                train_edge_mask,test_input_mask = get_test_MNAR_mask_double(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
            elif args.mar_mode == 2:
                train_edge_mask,test_input_mask = get_test_MNAR_mask_double_I(args.known, nrow, ncol, edge_attr_init[:int(nrow * ncol)])
        
    test_edge_mask = ~train_edge_mask
    double_test_edge_mask = torch.cat((test_edge_mask, test_edge_mask), dim=0)
    
    double_train_edge_mask = torch.cat((train_edge_mask, train_edge_mask), dim=0)  
    double_test_input_edge_mask = torch.cat((test_input_mask, test_input_mask), dim=0)  

    if args.correlation == 1:
        train_edge_cor_mask = torch.tensor([1] * len(edge_attr_infeature), dtype=torch.uint8)
        train_edge_no_cor_mask = torch.tensor([0] * len(edge_attr_infeature), dtype=torch.uint8)
    else:
        train_edge_cor_mask = torch.tensor([])
        train_edge_no_cor_mask = torch.tensor([])

    double_train_edge_mask = torch.cat((double_train_edge_mask, train_edge_cor_mask), dim=0)
    double_train_edge_mask = double_train_edge_mask.bool()

    double_test_input_edge_mask = torch.cat((double_test_input_edge_mask, train_edge_cor_mask), dim=0)
    double_test_input_edge_mask = double_test_input_edge_mask.bool()

    # Test
    double_test_edge_mask = torch.cat((double_test_edge_mask, train_edge_no_cor_mask),dim=0)
    double_test_edge_mask = double_test_edge_mask.bool()

    # TRUE indicates that directly deleting edge return masked edge mask
    # Train Mask Edge
    train_edge_index, train_edge_attr = mask_edge(edge_index, edge_attr, double_train_edge_mask, True)

    if args.correlation == 1:
        train_labels_1 = train_edge_attr[:int((train_edge_attr.shape[0] - len(edge_attr_infeature)) / 2), 0]
        train_labels_2 = edge_attr_infeature[:int(len(edge_attr_infeature) / 2), 0]
        train_labels = torch.cat((train_labels_1, train_labels_2), dim=0)
    else:
        train_labels = train_edge_attr[:int(train_edge_attr.shape[0]/2), 0]

    # Test Mask Edge
    test_edge_index, test_edge_attr = mask_edge(edge_index, edge_attr, double_test_edge_mask, True)
    test_labels = test_edge_attr[:int(test_edge_attr.shape[0] / 2), 0]
    assert (test_edge_attr.shape[0] / 2 == len(test_labels))
    test_input_index,test_input_edge_attr = mask_edge(edge_index,edge_attr,
                                                      double_test_input_edge_mask,True)

    # mask the y-values during training, i.e. how we split the training and test sets
    if args.miss_type == 'MCAR':
        train_y_mask = get_test_MCAR_mask_y(args.known,nrow)
    elif args.miss_type == 'MAR':
        train_y_mask = get_test_MCAR_mask_y(args.known,nrow)
    elif args.miss_type == 'MNAR':
        train_y_mask = get_test_MCAR_mask_y(args.known,nrow)
    
    test_y_mask = ~train_y_mask

    data = Data(x=x, y=y, nrow=nrow, ncol=ncol,
                ntrain = ntrain, ntest = ntest,
                edge_index=edge_index, edge_attr=edge_attr,
                train_y_mask=train_y_mask, test_y_mask=test_y_mask,
                edge_attr_init=edge_attr_init, edge_attr_infeature=edge_attr_infeature,
                train_edge_index=train_edge_index, train_edge_attr=train_edge_attr,
                train_edge_mask=train_edge_mask, train_labels=train_labels,
                test_edge_index=test_edge_index, test_edge_attr=test_edge_attr,
                test_edge_mask=~train_edge_mask, test_labels=test_labels,
                df_x=df_x, df_y=df_y, correlation_num = edge_attr_infeature.shape[0], # plus
                correlation = args.correlation,
                test_input_index = test_input_index,
                test_input_edge_attr = test_input_edge_attr,
                edge_attr_dim=train_edge_attr.shape[-1],
                user_num=df_x.shape[0],  # sample num
                num_node_features = args.node_dim
                )
    
    return data

def create_edge(df):
    n_row, n_col = df.shape
    edge_start = []
    edge_end = []
    for x in range(n_row):
        edge_start = edge_start + [x] * n_col  # obj
        edge_end = edge_end + list(n_row + np.arange(n_col))  # att
    edge_start_new = edge_start + edge_end
    edge_end_new = edge_end + edge_start
    return (edge_start_new, edge_end_new)

def create_edge_y(df_y,df_x):
    n_row, n_col = df_x.shape
    edge_start = []
    edge_end = []
    edge_start  = [n_col+1] * n_row
    for x in range(n_row):
        edge_start = edge_start + [x]
    edge_start_new = edge_start + edge_end
    edge_end_new = edge_end + edge_start
    return (edge_start_new, edge_end_new)

def create_edge_infeature(df):  
    n_sample, n_feature = df.shape
    edge_start_infeature = []
    edge_end_infeature = []

    for x in range(n_feature - 1):
        edge_start_infeature = edge_start_infeature + [(n_sample + x)] * (n_feature - x - 1)
        edge_end_infeature = edge_end_infeature + list(n_sample + np.arange(x + 1, n_feature))
    
    edge_start_infet = edge_start_infeature + edge_end_infeature
    edge_end_infet = edge_end_infeature + edge_start_infeature

    return (edge_start_infet, edge_end_infet)

def create_edge_infeature_new(df):
    n_sample, n_feature = df.shape
    edge_start_infeature = []
    edge_end_infeature = []

    edge_num = n_feature * n_feature

    edge_start_infeature_new = []
    edge_end_infeature_new = []
    for i in range(n_feature):
        edge_end_infeature = edge_end_infeature + [n_sample + i] * (n_feature)
        edge_start_infeature = edge_start_infeature + list(n_sample + np.arange(0,n_feature))

    edge_end_infeature = np.array(edge_end_infeature).reshape(1,-1)
    edge_start_infeature = np.array(edge_start_infeature).reshape(1,-1)    
    for j in range(edge_num):
        if edge_end_infeature[0,j] == edge_start_infeature[0,j]:
            continue
        else:
            edge_start_infeature_new = edge_start_infeature_new + [edge_start_infeature[0,j]]
            edge_end_infeature_new = edge_end_infeature_new + [edge_end_infeature[0,j]]
            
    return edge_end_infeature_new,edge_start_infeature_new

def create_edge_infeatures_y(df_x):
    n_sample, n_feature = df_x.shape
    edge_start_infeature_y = []
    edge_end_infeature_y = []
    edge_start_infeature_y = [n_feature+1]*n_feature
    for x in range(n_sample+1,n_sample+n_feature+1):
        edge_end_infeature_y = edge_end_infeature_y + [x]
    edge_start_infet = edge_start_infeature_y + edge_end_infeature_y
    edge_end_infet = edge_end_infeature_y + edge_start_infeature_y
    return (edge_start_infet, edge_end_infet)

def create_edge_attr(df):  
    nrow, ncol = df.shape
    edge_attr = []
    for i in range(nrow):
        for j in range(ncol):
            edge_attr.append([float(df.iloc[i, j])])
    edge_attr = edge_attr + edge_attr
    return edge_attr 

def create_edge_attr_concrete(df,concrete_num):
    nrow, ncol = df.shape
    edge_attr = []
    for i in range(nrow):
        for j in range(ncol):
            vector = np.zeros((1,concrete_num[j]))
            vector[df.iloc[i,j]] = 1
            edge_attr.append([float(df.iloc[i, j])])
    edge_attr = edge_attr + edge_attr
    return edge_attr 

def create_edge_attr_infeature_new(df_cor):  
    nrow, ncol = np.array(df_cor).shape
    edge_attr_infeat = []
    for i in range(nrow):
        for j in range(0, ncol):
            if i==j:
                continue
            else:
                edge_attr_infeat.append([float(df_cor.iloc[i, j])])
    edge_attr_infeature = edge_attr_infeat
    return edge_attr_infeature

def create_edge_attr_infeature(df_cor):
    nrow, ncol = df_cor.shape
    edge_attr_infeat = []
    for i in range(nrow):
        for j in range(i + 1, ncol):
            edge_attr_infeat.append([float(df_cor.iloc[i, j])])
    edge_attr_infeature = edge_attr_infeat + edge_attr_infeat
    return edge_attr_infeature

def create_node(df, mode, node_dim):
    node = []
    if mode == 0:
        nrow, ncol = df.shape
        feature_ind = np.array(range(ncol))
        feature_node = np.zeros((ncol, node_dim))
        feature_node[np.arange(ncol), feature_ind] = 1
        sample_node = [[1] * node_dim for i in range(nrow)]
        node = sample_node + feature_node.tolist()

    elif mode == 1:  # onehot sample and feature node
        nrow, ncol = df.shape
        feature_ind = np.array(range(ncol))
        feature_node = np.zeros((ncol, node_dim))
        feature_node[np.arange(ncol), feature_ind] = 1
        sample_node = np.zeros((nrow, node_dim))
        sample_node[:, 0] = 1
        node = sample_node.tolist() + feature_node.tolist()
    return node

def get_random_mask(prob, edge_num):
    random_mask = (torch.FloatTensor(edge_num, 1).uniform_() < prob).view(-1)
    return random_mask

def get_test_MCAR_mask(prob, nrow, ncol):
    mask = torch.FloatTensor()
    test_input_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(ncol):
        temp = (torch.FloatTensor(nrow, 1).uniform_() < prob).view(-1)
        mask = torch.cat((mask, temp), dim=-1)
    mask = mask.bool()
    test_input_mask = mask
    return mask,test_input_mask

def get_test_MAR_mask_single(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1]-1, 2): 
        column1 = matrix[:, i].cpu() 
        column2 = matrix[:, i + 1]
        if prob == 0.7:
            missing_value = np.percentile(column1, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column1, (2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column1, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        # mask value in [i+1] if i < missing_value and judgment < 0.5 
        # judgement guarentee the random missing in MAR
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 < missing_value,judgement>=line), test_mask[:, i + 1])
        for j in range(0,matrix.shape[0]):
            # Choose the slice of test_input edge
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask


def get_test_MAR_mask_single_I(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1], 1): 
        column1 = matrix[:, i].cpu() 
        column2 = matrix[:, i + 1]
        if prob == 0.7:
            missing_value = np.percentile(column1, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column1, 100-(2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column1, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        # mask value in [i+1] if i < missing_value and judgment < 0.5 
        # judgement guarentee the random missing in MAR
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 > missing_value,judgement>=line), test_mask[:, i + 1])
        for j in range(0,matrix.shape[0]):
            # Choose the slice of test_input edge
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask


def get_test_MAR_mask_double(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1], 2): 
        column1 = matrix[:, i].cpu() 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column1, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column1, (2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column1, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 < missing_value,judgement>=line), test_mask[:, i + 1])
        for j in range(0,matrix.shape[0]):
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask


def get_test_MAR_mask_double_I(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1], 2): 
        column1 = matrix[:, i].cpu() 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column1, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column1, 100-(2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column1, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 > missing_value,judgement>=line), test_mask[:, i + 1])
        for j in range(0,matrix.shape[0]):
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask

def get_test_MNAR_mask_single(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1]-1, 2): # 选择列中的偶数列
        column1 = matrix[:, i] # 当前选中的偶数列
        column2 = matrix[:, i + 1] # 下一列
        if prob > 0.5:
            missing_value = np.percentile(column2, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, (2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column2, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 < missing_value, judgement>=line),test_mask[:, i + 1]) 
        for j in range(0,matrix.shape[0]):
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask

def get_test_MNAR_mask_single_I(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1]-1, 2):
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1] 
        if prob > 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column2, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 > missing_value, judgement>=line),test_mask[:, i + 1]) 
        for j in range(0,matrix.shape[0]):
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask

def get_test_MNAR_mask_double(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.zeros(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1], 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1] 
        if prob > 0.5:
            missing_value = np.percentile(column2, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, (2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column2, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 < missing_value, judgement >= line),test_mask[:, i + 1]) 
        for j in range(0,matrix.shape[0]):
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask

def get_test_MNAR_mask_double_I(prob, nrow, ncol, edge):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones(matrix.shape, dtype=bool)
    test_input_mask = np.zeros(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1], 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1] 
        if prob > 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1 + 0.3) * 100)
            line = 5/7
        elif prob == 0.3:
            missing_value = np.percentile(column2, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 > missing_value, judgement >= line),test_mask[:, i + 1]) 
        for j in range(0,matrix.shape[0]):
            if test_mask[j,i+1]==0:
                test_input_mask[j,i+1] = 0
    for j in range(0,matrix.shape[0]):
        if np.all(test_input_mask[j] == 1):
            test_input_mask[j,:] = np.zeros(matrix.shape[1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    test_input_mask = torch.FloatTensor(test_input_mask).bool().reshape(-1)
    return test_mask,test_input_mask


def get_known_mask(known_prob, edge_num):
    known_mask = (torch.FloatTensor(edge_num, 1).uniform_() < known_prob).view(-1)
    return known_mask

def mask_edge(edge_index, edge_attr, mask, remove_edge):
    edge_index = edge_index.clone().detach()
    edge_attr = edge_attr.clone().detach()
    if remove_edge:
        edge_index = edge_index[:, mask]
        edge_attr = edge_attr[mask]
    else:
        edge_attr[~mask] = 0.
    return edge_index, edge_attr

def mask_edge_y(edge_attr, mask, remove_edge):
    edge_attr = edge_attr.clone().detach()
    if remove_edge:
        edge_attr = edge_attr[mask]
    else:
        edge_attr[~mask] = 0.
    return edge_attr

# get gpu usage
def get_gpu_memory_map():
    """Get the current gpu usage.
    Returns
    -------
    usage: dict
        Keys are device ids as integers.
        Values are memory usage as integers in MB.
    """
    result = subprocess.check_output(
        [
            'nvidia-smi', '--query-gpu=memory.used',
            '--format=csv,nounits,noheader'
        ], encoding='utf-8')
    # Convert lines into a dictionary
    gpu_memory = np.array([int(x) for x in result.strip().split('\n')])
    # gpu_memory_map = dict(zip(range(len(gpu_memory)), gpu_memory))
    return gpu_memory

def auto_select_gpu(memory_threshold = 7000, smooth_ratio=200, strategy='greedy'):
    gpu_memory_raw = get_gpu_memory_map() + 10
    if strategy=='random':
        gpu_memory = gpu_memory_raw/smooth_ratio
        gpu_memory = gpu_memory.sum() / (gpu_memory+10)
        gpu_memory[gpu_memory_raw>memory_threshold] = 0
        gpu_prob = gpu_memory / gpu_memory.sum()
        cuda = str(np.random.choice(len(gpu_prob), p=gpu_prob))
        print('GPU select prob: {}, Select GPU {}'.format(gpu_prob, cuda))
    elif strategy == 'greedy':
        cuda = np.argmin(gpu_memory_raw)
        print('GPU mem: {}, Select GPU {}'.format(gpu_memory_raw[cuda], cuda))
    return cuda

def get_test_MCAR_mask_y(prob, nrow):
    # generate one column mask vector for y
    test_mask = (torch.FloatTensor(nrow, 1).uniform_() < prob).view(-1)
    train_mask = test_mask.bool().reshape(-1)
    return train_mask

def get_test_MAR_mask_y(prob, nrow, ncol, edge, y):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones((nrow,1), dtype=bool)
    # choose one column in matrix X
    column1 = matrix[:,ncol-2].reshape(nrow,1).cpu()  
    missing_value = np.percentile(column1, (2*prob - 1) * 100) 
    judgement = np.random.uniform(0,1,column1.shape)
    # mask value in y if i < missing_value and judgment<0.5 
    # judgement guarentee the random missing in MAR
    test_mask= np.logical_and(np.logical_or(column1 < missing_value,judgement >= 0.5), test_mask)
    test_mask = test_mask.bool().reshape(-1)
    return test_mask

def get_test_MNAR_mask_y(prob, nrow, ncol, edge, y):
    matrix = edge.reshape(nrow, ncol)
    test_mask = np.ones((nrow,1), dtype=bool)
    # choose one column in matrix X
    column1 = y.reshape(nrow,1).cpu()  
    missing_value = np.percentile(column1, (2*prob - 1) * 100) 
    judgement = np.random.uniform(0,1,column1.shape)
    # mask value in y if i < missing_value and judgment<0.5 
    # judgement guarentee the random missing in MAR
    test_mask= np.logical_and(np.logical_or(column1 < missing_value,judgement >= 0.5), test_mask)
    test_mask = test_mask.bool().reshape(-1)
    return test_mask

def mcar_mask(prob,nrow, ncol):
    test_input_mask = np.ones((nrow,ncol), dtype=bool)
    temp = (torch.FloatTensor(nrow, ncol).uniform_() < prob)
    mask = temp.bool()
    # test_input_mask == train_input_mask
    return mask

def mar_mask_single(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol-1, 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column1, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column1, (2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column1, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 < missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mar_mask_single_I(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol-1, 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column1, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column1, 100-(2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column1, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 > missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mar_mask_double(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol, 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column1, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column1, (2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column1, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 < missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mar_mask_double_I(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol, 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column2, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 > missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mnar_mask_single(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol-1, 2): 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column2, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, (2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column2, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 < missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mnar_mask_single_I(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol-1, 2): 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column2, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 > missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mnar_mask_double(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol, 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column2, (2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, (2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column2, 0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 < missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mnar_mask_double_I(prob, nrow, ncol, matrix):
    test_mask = np.ones((nrow,ncol), dtype=bool)
    for i in range(0, ncol, 2): 
        column1 = matrix[:, i] 
        column2 = matrix[:, i + 1]
        if prob > 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1) * 100)
            line = 0.5
        elif prob == 0.5:
            missing_value = np.percentile(column2, 100-(2*prob - 1 + 0.2) * 100)
            line = 5/8
        elif prob == 0.3:
            missing_value = np.percentile(column2, 100-0.2 * 100)
            line = 7/8
        judgement = np.random.uniform(0,1,column2.shape)
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 > missing_value,judgement>=line), test_mask[:, i + 1])
    
    test_mask = torch.FloatTensor(test_mask).bool()
    return test_mask

def mask_edge(edge_index, edge_attr, mask, remove_edge):
    edge_index = edge_index.clone().detach()
    edge_attr = edge_attr.clone().detach()
    if remove_edge:
        edge_index = edge_index[:, mask]
        edge_attr = edge_attr[mask]
    else:
        edge_attr[~mask] = 0.
    return edge_index, edge_attr

def generatecoefficient(X):
    df = pd.DataFrame(X)
    coefficients_df = pd.DataFrame(np.nan, index=df.columns, columns=df.columns)
    for i in df.columns:
        for j in df.columns:
            if i != j:
                valid_data = df[[i, j]].dropna()
                X_col = valid_data[i]  
                y = valid_data[j]    

                if len(X_col) > 20 and len(X_col.unique()) > 1:
                    X_col = sm.add_constant(X_col)  
                    try:
                        model = sm.OLS(y, X_col).fit()
                        if(np.abs(model.params[i])<0.01):
                            coefficients_df.loc[i, j] = 0  
                        elif(model.params[i]>0.):
                            coefficients_df.loc[i, j] = 1  
                        else:
                            coefficients_df.loc[i, j] = -1  
                    except (KeyError, IndexError):
                        coefficients_df.loc[i, j] = 0  
                else:
                    coefficients_df.loc[i, j] = 0  
            
            elif i==j:
                coefficients_df.loc[i, j] = 1  
    print(coefficients_df)
    return coefficients_df

# threshold = 0.05,0.1,0.15
def generatecoefficient_Spearman(X, threshold=0.05):
    df = pd.DataFrame(X)
    
    coefficients_df = pd.DataFrame(np.nan, index=df.columns, columns=df.columns)
    for i in df.columns:
        for j in df.columns:
            if i != j:
                spearman_corr = df[[i, j]].corr(method='spearman').iloc[0, 1]

                if np.abs(spearman_corr) < threshold:
                    coefficients_df.loc[i, j] = 0
                elif spearman_corr > 0:
                    coefficients_df.loc[i, j] = 1
                else:
                    coefficients_df.loc[i, j] = -1
            elif i == j:
                coefficients_df.loc[i, j] = 1 
    print(coefficients_df)
    return coefficients_df

def generatecoefficient_Spearman_normal(X, threshold=0.05):

    df = pd.DataFrame(X)
    
    coefficients_df = pd.DataFrame(np.nan, index=df.columns, columns=df.columns)

    for i in df.columns:
        for j in df.columns:
            if i != j:
                spearman_corr = df[[i, j]].corr(method='spearman').iloc[0, 1]
                if np.abs(spearman_corr) < threshold:
                    coefficients_df.loc[i, j] = 0
                else:
                    coefficients_df.loc[i,j] = spearman_corr
            elif i == j:
                coefficients_df.loc[i, j] = 1  
    print(coefficients_df)
    return coefficients_df

# possible algorithm to choose sign indicator from estimated spearman coefficients
def generatecoefficient_Spearman_gap(X):
    df = pd.DataFrame(X)
    print(df.corr('spearman', min_periods=1))
    selected_coefficients_df = pd.DataFrame(0, index=df.columns, columns=df.columns)
    for i in df.columns:
        correlations = df.corrwith(df[i], method='spearman')
        correlations = correlations.drop(labels=[i]) 
        correlations_abs_sorted = correlations.abs().sort_values(ascending=False)
        
        max_gap_index = np.argmax(np.diff(correlations_abs_sorted))+1
    
        selected_variables = correlations_abs_sorted.index[:max_gap_index-1]
        
        for j in selected_variables:
            selected_coefficients_df.loc[i, j] = np.sign(correlations[j])

    print(selected_coefficients_df)
    return selected_coefficients_df



