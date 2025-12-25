import time
import argparse
import sys
import os
import os.path as osp

import numpy as np
import torch
import pandas as pd

from training.gnn_mdi import train_gnn_mdi
from uci.uci_data import load_data
from utils.utils import auto_select_gpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--domain', type=str, default='uci')
    parser.add_argument('--data', type=str, default='concrete')
    parser.add_argument('--train_edge', type=float, default=0.7)
    parser.add_argument('--split_sample', type=float, default=0.)
    parser.add_argument('--split_by', type=str, default='y') # 'y', 'random'
    parser.add_argument('--split_train', action='store_true', default=False)
    parser.add_argument('--split_test', action='store_true', default=False)
    parser.add_argument('--train_y', type=float, default=0.7)
    parser.add_argument('--node_mode', type=int, default=0)  
    # 0: feature onehot, sample all 1; 1: all onehot
    parser.add_argument('--model_types', type=str, default='EGSAGE_EGSAGE_EGSAGE') 
    parser.add_argument('--post_hiddens', type=str, default=None,) # default to be 1 hidden of node_dim
    parser.add_argument('--concat_states', action='store_true', default=False)
    parser.add_argument('--norm_embs', type=str, default=None,) # default to be all true
    parser.add_argument('--aggr', type=str, default='mean',) # 聚合方式默认为取均值
    parser.add_argument('--node_dim', type=int, default=64)
    parser.add_argument('--edge_dim', type=int, default=64)
    parser.add_argument('--edge_mode', type=int, default=1)  # 0: use it as weight; 1: as input to mlp
    parser.add_argument('--gnn_activation', type=str, default='relu') # GNN中的默认激励函数为RELU
    parser.add_argument('--impute_hiddens', type=str, default='64') # 默认MLP为单隐藏层 节点数为64
    parser.add_argument('--impute_activation', type=str, default='relu') # MLP中的默认激励函数为RELU
    parser.add_argument('--epochs', type=int, default=15000)
    parser.add_argument('--opt', type=str, default='adam') # 使用Adam下降法
    parser.add_argument('--opt_scheduler', type=str, default='none')
    parser.add_argument('--opt_restart', type=int, default=0)
    parser.add_argument('--opt_decay_step', type=int, default=1000)
    parser.add_argument('--opt_decay_rate', type=float, default=0.9)
    parser.add_argument('--dropout', type=float, default=0.)
    parser.add_argument('--weight_decay', type=float, default=0.) # 防止过拟合 L2正则化
    parser.add_argument('--lr', type=float, default=0.001) # 学习步长
    parser.add_argument('--known', type=float, default=0.7) # 1 - edge dropout rate 说明默认的预测集(也就是test)有0.3
    parser.add_argument('--auto_known', action='store_true', default=False)
    parser.add_argument('--loss_mode', type=int, default = 0) # 0: loss on all train edge, 1: loss only on unknown train edge
    parser.add_argument('--valid', type=float, default=0.) # valid-set ratio 默认是设置为0
    parser.add_argument('--seed', type=int, default=0) # 默认种子
    parser.add_argument('--save_model', action='store_true', default=False) 
    parser.add_argument('--save_prediction', action='store_true', default=False)
    parser.add_argument('--transfer_dir', type=str, default=None)
    parser.add_argument('--transfer_extra', type=str, default='')
    parser.add_argument('--mode', type=str, default='train') # train/debug

    parser.add_argument('--comment', type=str, default='v1')
    args = parser.parse_args()
    

    # select device 选择设备 是否支持GPU
    if torch.cuda.is_available():
        cuda = auto_select_gpu()
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda)
        print('Using GPU {}'.format(os.environ['CUDA_VISIBLE_DEVICES']))
        device = torch.device('cuda:{}'.format(cuda))
    else:
        print('Using CPU')
        device = torch.device('cpu')

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ## new 注意seed 每一次完整训练的结果会保存在文件夹0中
    for args.data in ['concrete']:
    # for args.data in ['concrete', 'energy', 'housing', 'wine', 'yacht']:
    # for args.data in [ 'kin8nm', 'naval', 'power', 'protein']:
        data = load_data(args)
        args.dropout = 0
        args.seed = 825
        args.loss_mode = 1
        log_path = './uci/mdi_results/results/gnn_mdi_{}/{}/{}/'.format(args.comment, args.data, args.seed)

        if not os.path.isdir(log_path):
            os.makedirs(log_path)
        print(args)
        # if os.path.isdir(log_path):
        #     if len(os.listdir(log_path))>0:
        #         print('Directory exists, skip training')
        #         continue
        #     else:
        #         print('Directory exists, no content, re-initialize training')
        #         shutil.rmtree(log_path)

        train_gnn_mdi(data, args, log_path, device)

if __name__ == '__main__':
    main()

