import time
import argparse
import sys
import os
import os.path as osp

import numpy as np
import torch
import pandas as pd

from data_process import load_data,auto_select_gpu
from train_gnn import train_gnn

def main():
    parser = argparse.ArgumentParser()
    # choose data
    parser.add_argument('--data', type=str, default='Concrete')
    # model configuration
    parser.add_argument('--epochs', type=int, default=20000)
    parser.add_argument('--model_types', type=str, default='UBCGNN_UBCGNN_UBCGNN')  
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
    
    # loss_mode -- if you only need to compute loss on the edges being dropped, then set loss mode=1
    parser.add_argument('--train_pred_part', type=int, default=0)
    parser.add_argument('--loss_mode', type=int, default=1)

    parser.add_argument('--mode', type=str, default='train') 
    parser.add_argument('--save_model', action='store_true', default=True)
    parser.add_argument('--save_prediction', action='store_true', default=False)
    parser.add_argument('--transfer_dir', type=str, default=None)
    parser.add_argument('--seed', type=int, default=0)
    # if validation is needed
    parser.add_argument('--valid', type=int, default=0)
    # edgedropout rate in the bipartite graph
    parser.add_argument('--edgedropout', type=float, default=0)

    # optimizer
    parser.add_argument('--opt', type=str, default='adam')
    parser.add_argument('--opt_scheduler', type=str, default='none')
    parser.add_argument('--opt_restart', type=int, default=0)
    parser.add_argument('--opt_decay_step', type=int, default=1000)
    parser.add_argument('--opt_decay_rate', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.)
    parser.add_argument('--lr', type=float, default=0.001)

    # missing mechanism
    parser.add_argument('--miss_type', type=str, default='MAR')
    parser.add_argument('--train_prob', type=float, default=1)
    parser.add_argument('--train_y_prob', type=float, default=1)
    parser.add_argument('--mar_mode', type=int, default=1)
    parser.add_argument('--mnar_mode', type=int, default=1)

    # known -- 1-missing ratio
    parser.add_argument('--known', type=float, default=0.7)
    
    # if correlation = 1 then set new = 1
    parser.add_argument('--new', type=float, default=0)
    
    # if attention weight vector need to be recorded set --record 1
    parser.add_argument('--record', type=float, default=0)
    
    # edgedropout rate in the complete directed graph
    parser.add_argument('--edgedropout_cor', type=float, default=0.7)
    
    # correlation estimator -- choose different strategy
    parser.add_argument('--correlation', type=int, default=1)  
    parser.add_argument('--cor_method', type=str, default='spearman') # pearson \kendall \spearman 
    args = parser.parse_args()
    
    if torch.cuda.is_available():
        cuda = auto_select_gpu()
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda)
        print('Using GPU {}'.format(os.environ['CUDA_VISIBLE_DEVICES']))
        device = torch.device('cuda:{}'.format(cuda))
    else:
        print('Using CPU')
        device = torch.device('cpu')

    seed = args.seed
    np.random.seed(seed)
    torch.manual_seed(seed)

    args.data = 'Concrete'
    args.seed = 825
    args.known = 0.7
    args.miss_type = 'MNAR'
    args.model_types = 'UBCGNN_UBCGNN_UBCGNN'
    # args.model_types = 'UBCGNNshare_UBCGNNshare_UBCGNNshare'
    args.epochs = 20000
    args.dropout = 0.3
    args.aggr = 'mean'
    # args.aggr = 'add'
    args.train_pred_part = 0
    args.correlation = 1
    args.opt_decay_rate = 0.9
    args.edgedropout = 0.5
    args.opt_decay_step = 1000
    args.edgedropout_cor = 0.5
    args.loss_mode = 1
    args.lr = 0.002
    args.record = 0
    print(args)

    # load data
    data = load_data(args)

    # save the output
    log_path = './result/{}/{}/{}_{}/'.format(args.seed,args.data,args.miss_type,args.model_types[:15])
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    cmd_input = 'python ' + ' '.join(sys.argv) + '\n'
    with open(osp.join(log_path, 'cmd_input.txt'), 'a') as f:
        f.write(cmd_input)

    train_gnn(data,args,log_path,device)

if __name__ == '__main__':
    main()
