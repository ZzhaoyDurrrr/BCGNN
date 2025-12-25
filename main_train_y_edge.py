import time
import argparse
import sys
import os
import os.path as osp

import numpy as np
import torch
import pandas as pd

from data_process import load_data,auto_select_gpu
from train_gnn_y import train_gnn_y
from train_gnn_y_crossentropy import train_gnn_y_crossentropy


def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--data', type=str, default='Wine')
    parser.add_argument('--epochs', type=int, default=20000)
    parser.add_argument('--model_types', type=str, default='UBCGNN_UBCGNN_UBCGNN') 
    parser.add_argument('--norm_embs', action='store_true', default=True)    
    parser.add_argument('--node_mode', type=int, default=0)
    parser.add_argument('--edge_mode', type=int, default=1)
    parser.add_argument('--node_dim', type=int, default=64)
    parser.add_argument('--edge_dim', type=int, default=64)
    parser.add_argument('--post_hiddens', type=str, default=None)
    parser.add_argument('--predict_hiddens', type=str, default='64')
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

    parser.add_argument('--opt', type=str, default='adam')
    parser.add_argument('--opt_scheduler', type=str, default='none')
    parser.add_argument('--opt_restart', type=int, default=0)
    parser.add_argument('--opt_decay_step', type=int, default=1000)
    parser.add_argument('--opt_decay_rate', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.)
    parser.add_argument('--lr', type=float, default=0.001)

    parser.add_argument('--miss_type', type=str, default='MCAR')
    parser.add_argument('--train_prob', type=float, default=1)
    parser.add_argument('--train_y_prob', type=float, default=1)
    parser.add_argument('--known', type=float, default=0.7)
    parser.add_argument('--mar_mode', type=int, default=1)
    parser.add_argument('--mnar_mode', type=int, default=1)
    
    parser.add_argument('--new', type=int, default=1)
    parser.add_argument('--edgedropout', type=float, default=0.7)
    parser.add_argument('--edgedropout_y', type=float, default=0.8)
    parser.add_argument('--correlation', type=int, default=1)   
    parser.add_argument('--cor_method', type=str, default='spearman') 

    args = parser.parse_args()
    
    args.data = 'Wine_y'
    args.seed = 825
    args.miss_type = 'MAR'
    args.mar_mode = 2
    args.model_types = 'UBCGNN_UBCGNN_UBCGNN'
    args.epochs = 15000
    args.dropout = 0.2
    args.train_pred_part = 0
    args.correlation = 1
    args.lr = 0.01
    args.new = 1
    args.edgedropout = 0.7
    args.edgedropout_y = 0.5
    args.opt_decay_step = 1000
    args.known = 0.5
    print(args)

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

    data = load_data(args)
    
    log_path = './result_y/{}/{}/{}_{}/'.format(seed,args.data,args.miss_type,args.model_types[:15])
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    cmd_input = 'python ' + ' '.join(sys.argv) + '\n'
    with open(osp.join(log_path, 'cmd_input.txt'), 'a') as f:
        f.write(cmd_input)

    # choose these two functions according to the target label
    
    train_gnn_y(data,args,log_path,device)    
    # train_gnn_y_crossentropy(data,args,log_path,device)

if __name__ == '__main__':
    main()
