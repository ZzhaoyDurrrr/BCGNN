import time
import argparse
import sys
import os
import inspect
import os.path as osp

import numpy as np
from sklearn import preprocessing
import torch
import pandas as pd

from baseline import baseline_mdi

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='housing')
    parser.add_argument('--train_edge', type=float, default=0.7)
    parser.add_argument('--split_sample', type=float, default=0.)
    parser.add_argument('--node_mode', type=int, default=0) 
    parser.add_argument('--miss_type', type=str, default='MCAR')
    parser.add_argument('--method', type=str, default='mean')
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--known', type=int, default=0.5)
    parser.add_argument('--best_level', action='store_true', default=False)
    parser.add_argument('--comment', type=str, default='v1')
    parser.add_argument('--mar_mode', type=int, default=1)
    parser.add_argument('--mnar_mode', type=int, default=1)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    args.seed = 825
    args.known = 0.7
    best_levels = {'mean':0, 'knn':2, 'svd':2, 'mice':0, 'spectral':1}

    for args.data in ['Concrete']:
        for args.miss_type in ['MCAR','MAR','MNAR']:
            for args.method in ['mean', 'knn', 'svd', 'mice', 'spectral']:
                if args.best_level:
                    args.level = best_levels[args.method]
                    print("using best level {} for {}".format(args.level,args.method))
                data = load_data(args)
                log_path = './baselines_0.7_result/{}'.format(args.method)
                if not os.path.isdir(log_path):
                    os.makedirs(log_path)
                baseline_mdi(data, args, log_path)

def load_data(args):
    work_path = osp.dirname(osp.abspath(inspect.getfile(inspect.currentframe())))
    df_np = np.loadtxt(work_path+'/data/{}.txt'.format(args.data))
    df_x = pd.DataFrame(df_np[:,:-1]) 
    x = df_x.values
    min_max_scaler = preprocessing.MinMaxScaler()
    x_scaled = min_max_scaler.fit_transform(x)
    df_x = pd.DataFrame(x_scaled)
    df_x = np.array(df_x)
    return df_x

if __name__ == '__main__':
    main()