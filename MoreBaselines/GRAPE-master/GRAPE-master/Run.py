import time
import argparse
import sys
import os
import os.path as osp
import numpy as np
import torch
import pandas as pd
from data_process import load_data,load_data_y,auto_select_gpu
from train_gnn import train_gnn


def Run_x():
    parser = argparse.ArgumentParser()
    # data 部分
    parser.add_argument('--data', type=str, default='test_cor')
    # model 部分
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--model_types', type=str, default='edgeGCN_edgeGCN_edgeGCN')  # gnn_layer_num = len / edgeGSAGE、edgeGCN、edgeGAT
    parser.add_argument('--norm_embs', action='store_true', default=True)    
    parser.add_argument('--node_mode', type=int, default=0)
    parser.add_argument('--edge_mode', type=int, default=1)
    parser.add_argument('--node_dim', type=int, default=64)
    parser.add_argument('--edge_dim', type=int, default=64)
    parser.add_argument('--post_hiddens', type=str, default=None)
    parser.add_argument('--dropout', type=float, default=0)
    parser.add_argument('--gnn_activation', type=str, default='relu')
    parser.add_argument('--aggr', type=str, default='add')
    parser.add_argument('--concat_states', action='store_true', default=False)
    parser.add_argument('--impute_hiddens', type=str, default='64')
    parser.add_argument('--impute_activation', type=str, default='relu')
    parser.add_argument('--train_pred_part', type=int, default=0)
    parser.add_argument('--loss_mode', type=int, default=1)
    parser.add_argument('--mode', type=str, default='train') # debug
    parser.add_argument('--save_model', action='store_true', default=True)
    parser.add_argument('--save_prediction', action='store_true', default=False)
    parser.add_argument('--transfer_dir', type=str, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--valid', type=int, default=0)
    parser.add_argument('--edgedropout', type=float, default=0)

    # 优化器 默认是Adam型优化 
    parser.add_argument('--opt', type=str, default='adam')
    parser.add_argument('--opt_scheduler', type=str, default='none')
    parser.add_argument('--opt_restart', type=int, default=0)
    parser.add_argument('--opt_decay_step', type=int, default=1000)
    parser.add_argument('--opt_decay_rate', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--loss_with_MAG', type=int, default=0)

    # mask 部分 默认是随机损失
    parser.add_argument('--miss_type', type=str, default='MCAR')
    parser.add_argument('--train_prob', type=float, default=1)
    parser.add_argument('--train_y_prob', type=float, default=1)
    parser.add_argument('--known', type=float, default=0.7)
    parser.add_argument('--new', type=float, default=0)
    parser.add_argument('--record', type=float, default=0)

    # cor 部分
    parser.add_argument('--correlation', type=int, default=1)   # 0-  / 1- feature / 2 sample
    parser.add_argument('--cor_method', type=str, default='spearman') # pearson \kendall \spearman \attention

    args = parser.parse_args()
    print(args)

    # 选择设备
    if torch.cuda.is_available():
        cuda = auto_select_gpu()
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda)
        print('Using GPU {}'.format(os.environ['CUDA_VISIBLE_DEVICES']))
        device = torch.device('cuda:{}'.format(cuda))
    else:
        print('Using CPU')
        device = torch.device('cpu')
    
    args.known = 0.5
    for seed in [825]:
        for dataname in ['Concrete']:
            for model in ['edgeGSAGEcorsoftmaxmproj_edgeGSAGEcorsoftmaxmproj_edgeGSAGEcorsoftmaxmproj']:
                for miss_type in ['MCAR']:
                    if model == 'edgeGSAGEcorsoftmaxmproj_edgeGSAGEcorsoftmaxmproj_edgeGSAGEcorsoftmaxmproj':
                        args.correlation = 1
                        args.new = 2
                        temp = 'Astp'
                        args.loss_with_MAG = 0
                        args.lr = 0.001
                        args.opt_decay_rate = 0.9 
                        args.opt_decay_step = 1000
                        args.edgedropout = 0.7
                    else:
                        args.correlation = 0
                        args.new = 0
                        temp = 'GRAPE'
                        args.lr = 0.001
                        args.loss_with_MAG = 0

                    args.seed = seed
                    args.data = dataname
                    args.miss_type = miss_type
                    args.model_types = model
                    args.epochs = 15000
                    args.dropout = 0.2
                    args.train_pred_part = 0
                    args.loss_mode = 1
                    args.record = 0
                    args.cor_method = 'spearman'
                    print(args)
                    np.random.seed(seed)
                    torch.manual_seed(seed)

                    data = load_data(args)
                    log_path = 'D:/论文/Graph/result_SCA_0.5/{}/{}/{}_{}/'.format(seed,args.data,args.miss_type,temp)
                    if not os.path.exists(log_path):
                        os.makedirs(log_path)

                    cmd_input = 'python ' + ' '.join(sys.argv) + '\n'
                    with open(osp.join(log_path, 'cmd_input.txt'), 'a') as f:
                        f.write(cmd_input)

                    train_gnn(data,args,log_path,device)

    args.known = 0.5
    for seed in [825]:
        for dataname in ['Yacht']:
            for model in ['edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue']:
                for miss_type in ['MCAR','MAR']:
                    if model == 'edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue':
                        args.correlation = 1
                        args.new = 1 
                        temp = 'Astp'
                        args.loss_with_MAG = 0
                        args.lr = 0.001
                        args.opt_decay_rate = 0.9 
                        args.opt_decay_step = 1000
                        args.edgedropout = 0.7
                    else:
                        args.correlation = 0
                        args.new = 0
                        temp = 'GRAPE'
                        args.lr = 0.001
                        args.loss_with_MAG = 0

                    args.seed = seed
                    args.data = dataname
                    args.miss_type = miss_type
                    args.model_types = model
                    args.epochs = 15000
                    args.dropout = 0.2
                    args.train_pred_part = 0
                    args.loss_mode = 1
                    args.record = 0
                    args.cor_method = 'spearman'
                    print(args)
                    np.random.seed(seed)
                    torch.manual_seed(seed)

                    data = load_data(args)
                    log_path = 'D:/论文/Graph/result_SCA_0.5/{}/{}/{}_{}/'.format(seed,args.data,args.miss_type,temp)
                    if not os.path.exists(log_path):
                        os.makedirs(log_path)

                    cmd_input = 'python ' + ' '.join(sys.argv) + '\n'
                    with open(osp.join(log_path, 'cmd_input.txt'), 'a') as f:
                        f.write(cmd_input)

                    train_gnn(data,args,log_path,device)

    args.known = 0.5
    for seed in [825]:
        for dataname in ['Concrete']:
            for model in ['edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue']:
                for miss_type in ['MCAR']:
                    if model == 'edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue_edgeGSAGEcorsoftmaxmtrue':
                        args.correlation = 1
                        args.new = 1 
                        temp = 'Astp'
                        args.loss_with_MAG = 11
                        args.lr = 0.001
                        args.opt_decay_rate = 0.9 
                        args.opt_decay_step = 1000
                        args.edgedropout = 0.7
                    else:
                        args.correlation = 0
                        args.new = 0
                        temp = 'GRAPE'
                        args.lr = 0.001
                        args.loss_with_MAG = 0

                    args.seed = seed
                    args.data = dataname
                    args.miss_type = miss_type
                    args.model_types = model
                    args.epochs = 15000
                    args.dropout = 0.2
                    args.train_pred_part = 0
                    args.loss_mode = 1
                    args.record = 0
                    args.cor_method = 'spearman'
                    print(args)
                    np.random.seed(seed)
                    torch.manual_seed(seed)

                    data = load_data(args)
                    log_path = 'D:/论文/Graph/result_SCA_0.5/{}/{}/{}_{}/'.format(seed,args.data,args.miss_type,temp)
                    if not os.path.exists(log_path):
                        os.makedirs(log_path)

                    cmd_input = 'python ' + ' '.join(sys.argv) + '\n'
                    with open(osp.join(log_path, 'cmd_input.txt'), 'a') as f:
                        f.write(cmd_input)

                    train_gnn(data,args,log_path,device)
    






def main():
    Run_x()

if __name__ == '__main__':
    main()