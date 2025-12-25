import numpy as np
import cvxopt
from fancyimpute import SimpleFill, KNN, IterativeImputer, IterativeSVD, SoftImpute
import pandas as pd
from sklearn import preprocessing
import pickle
import os
import time
import torch
import scipy.stats as stats

def baseline_mdi(data, args, log_path):
    t0 = time.time()
    nrow = data.shape[0]
    ncol = data.shape[1]
    if args.miss_type == 'MCAR':
        train_edge_mask = get_test_MCAR_mask(args.known, nrow, ncol)
    elif args.miss_type == 'MAR':
        if ncol % 2 == 1:
            if args.mar_mode == 1:
                train_edge_mask = get_test_MAR_mask_single(args.known, data)
            elif args.mar_mode == 2:
                train_edge_mask = get_test_MAR_mask_single_I(args.known, data)
        else:
            if args.mar_mode == 1:
                train_edge_mask = get_test_MAR_mask_double(args.known, data)
            elif args.mar_mode == 2:
                train_edge_mask = get_test_MAR_mask_double_I(args.known, data)
    elif args.miss_type == 'MNAR':
        if ncol % 2 == 1:
            if args.mnar_mode == 1:
                train_edge_mask = get_test_MNAR_mask_single(args.known, data)
            elif args.mnar_mode == 2:
                train_edge_mask = get_test_MNAR_mask_single_I(args.known, data)
        else:
            if args.mnar_mode == 1:
                train_edge_mask = get_test_MNAR_mask_double(args.known, data)
            elif args.mnar_mode == 2:
                train_edge_mask = get_test_MNAR_mask_double_I(args.known, data)

    
    X, X_incomplete = construct_missing_X_from_mask(train_edge_mask, data) 
    t_load = time.time()

    X_filled = baseline_inpute(X_incomplete, args.method, args.level)
    t_impute = time.time()
    
    mask = np.isnan(X_incomplete)
    print("Now Use {} in {}".format(args.method,args.data))
    diff = X[mask] - X_filled[mask]
    mae = np.mean(np.abs(diff))
    mse = np.mean(diff**2)

    t_test = time.time()

    obj = dict()
    obj['args'] = args
    obj['mse'] = mse
    obj['mae'] = mae
    obj['load_time'] = t_load - t0
    obj['impute_time'] = t_impute - t_load
    obj['test_time'] = t_test - t_impute
    print('rmse: {:.3g}, mae: {:.3g}'.format(mse,mae))
    log_path = './baselines_0.7/{}/{}_{}_mae.txt'.format(args.method, args.data, args.miss_type)
    np.savetxt(log_path,mae.reshape(1,-1))

def baseline_inpute(X_incomplete, method='mean',level=0): 

    if method == 'mean': # mean imputation
        X_filled_mean = SimpleFill().fit_transform(X_incomplete)
        return X_filled_mean
    elif method == 'knn': # knn imputation
        k = [3,10,50][level]
        X_filled_knn = KNN(k=k, verbose=False).fit_transform(X_incomplete)
        return X_filled_knn
    elif method == 'svd': # svd imputation
        rank = [np.ceil((X_incomplete.shape[1]-1)/10),np.ceil((X_incomplete.shape[1]-1)/5),X_incomplete.shape[1]-1][level]
        X_filled_svd = IterativeSVD(rank=int(rank),verbose=False).fit_transform(X_incomplete)
        return X_filled_svd
    elif method == 'mice': # mice imputation
        max_iter = [3,10,50][level]
        X_filled_mice = IterativeImputer(max_iter=max_iter).fit_transform(X_incomplete)
        if X_filled_mice.shape[1]!=X_incomplete.shape[1]:
            return X_incomplete
        else:
            return X_filled_mice
    elif method == 'spectral': # spectral imputation
        sparsity = [0.5,None,3][level]
        X_filled_spectral = SoftImpute(shrinkage_value=sparsity).fit_transform(X_incomplete)
        return X_filled_spectral
    else:
        raise NotImplementedError


def construct_missing_X_from_mask(train_mask, df):
    nrow, ncol = df.shape
    data_incomplete = np.zeros((nrow, ncol))
    data_complete = np.zeros((nrow, ncol)) 
    train_mask = train_mask.reshape(nrow, ncol)
    for i in range(nrow):
        for j in range(ncol):
            data_complete[i,j] = df[i,j]
            if train_mask[i,j]:
                data_incomplete[i,j] = df[i,j]
            else:
                data_incomplete[i,j] = np.NaN
    return data_complete, data_incomplete

def get_test_MCAR_mask(prob, nrow, ncol):
    mask = torch.FloatTensor()
    for i in range(ncol):
        temp = (torch.FloatTensor(nrow, 1).uniform_() < prob).view(-1)
        mask = torch.cat((mask, temp), dim=-1)
    mask = mask.bool()
    return mask

def get_test_MAR_mask_single(prob,df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1]-1, 2): 
        column1 = matrix[:, i]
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
        # mask value in [i+1] if i < missing_value and judgment < 0.5 
        # judgement guarentee the random missing in MAR
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 < missing_value,judgement>=line), test_mask[:, i + 1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask

def get_test_MAR_mask_single_I(prob,df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1]-1, 2): 
        column1 = matrix[:, i]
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
        # mask value in [i+1] if i < missing_value and judgment < 0.5 
        # judgement guarentee the random missing in MAR
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 > missing_value,judgement>=line), test_mask[:, i + 1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask


def get_test_MAR_mask_double(prob,df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1], 2): 
        column1 = matrix[:, i]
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
        # mask value in [i+1] if i < missing_value and judgment < 0.5 
        # judgement guarentee the random missing in MAR
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 < missing_value,judgement>=line), test_mask[:, i + 1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask


def get_test_MAR_mask_double_I(prob,df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1], 2): 
        column1 = matrix[:, i]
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
        # mask value in [i+1] if i < missing_value and judgment < 0.5 
        # judgement guarentee the random missing in MAR
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column1 > missing_value,judgement>=line), test_mask[:, i + 1])
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask


def get_test_MNAR_mask_single(prob, df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
    for i in range(0, matrix.shape[1]-1, 2): 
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
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask



def get_test_MNAR_mask_single_I(prob, df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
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
        test_mask[:, i + 1] = np.logical_and(np.logical_or(column2 > missing_value, judgement >= line),test_mask[:, i + 1]) 
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask

def get_test_MNAR_mask_double(prob,df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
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
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask


def get_test_MNAR_mask_double_I(prob,df):
    matrix = df
    test_mask = np.ones(matrix.shape, dtype=bool)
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
    test_mask = torch.FloatTensor(test_mask).bool().reshape(-1)
    return test_mask


