import pandas as pd
import os.path as osp
import inspect
from torch_geometric.data import Data
from sklearn import preprocessing

import torch
import random
import numpy as np
import pdb

from utils.utils import get_known_mask, mask_edge

# 根据数据框创建每个Node内部的 Node embedding 
# 返回一个一维向量[sample_node_embedding,feature-node_embedding]
def create_node(df, mode):
    if mode == 0: # onehot feature node, all 1 sample node
        nrow, ncol = df.shape
        feature_ind = np.array(range(ncol)) # 与特征数量一致的索引向量
        feature_node = np.zeros((ncol,ncol)) 
        feature_node[np.arange(ncol), feature_ind] = 1
        # 构造一个二维数组 生成nrow个长度为ncol的全1向量
        # Node embedding -- VD(0)设置为全1向量 VF(0)设置为onehot向量
        sample_node = [[1]*ncol for i in range(nrow)] 
        node = sample_node + feature_node.tolist() # 此处的+是拼接
    elif mode == 1: # onehot sample and feature node
        nrow, ncol = df.shape
        feature_ind = np.array(range(ncol))
        feature_node = np.zeros((ncol,ncol+1))
        # 特征节点VF同样为one hot
        feature_node[np.arange(ncol), feature_ind+1] = 1
        sample_node = np.zeros((nrow,ncol+1))
        sample_node[:,0] = 1 # ?
        node = sample_node.tolist() + feature_node.tolist()
    return node

# 根据数据框创建表示边的向量 根据样本节点与特征节点的二分图性质 
def create_edge(df):
    n_row, n_col = df.shape
    edge_start = []
    edge_end = []
    for x in range(n_row):
        edge_start = edge_start + [x] * n_col # obj
        edge_end = edge_end + list(n_row+np.arange(n_col)) # att    
    edge_start_new = edge_start + edge_end
    edge_end_new = edge_end + edge_start
    return (edge_start_new, edge_end_new)

# 加入边的属性 最后返回的edge_attr是一个一维向量
# 注意此处的edge_attr 与 [edge_start_new,edge_end_new]是匹配的
def create_edge_attr(df):
    nrow, ncol = df.shape
    edge_attr = []
    for i in range(nrow):
        for j in range(ncol):
            edge_attr.append([float(df.iloc[i,j])])
    edge_attr = edge_attr + edge_attr # 拼接 因为Edge矩阵中无向边有重合
    return edge_attr

# get_data引用了前面create_node和create_edge方法
def get_data(df_X, df_y, node_mode, train_edge_prob, split_sample_ratio, split_by, train_y_prob, seed=0, normalize=True):
    # 首先检查df_Y的形状，如果它只有一维，则将其转化为numpy数组；如果是二维，那么取第一列转为numpy数组
    if len(df_y.shape)==1:
        df_y = df_y.to_numpy()
    elif len(df_y.shape)==2:
        df_y = df_y[0].to_numpy()
    # 如果normalize为1 对数据进行归一化处理 使用minmax方法
    if normalize:
        x = df_X.values
        min_max_scaler = preprocessing.MinMaxScaler()
        x_scaled = min_max_scaler.fit_transform(x)
        df_X = pd.DataFrame(x_scaled)
    
    edge_start, edge_end = create_edge(df_X)
    # 纵向拼接edge_start和edge_end得到edge_index 并得到对应的edge_attr
    edge_index = torch.tensor([edge_start, edge_end], dtype=int)
    edge_attr = torch.tensor(create_edge_attr(df_X), dtype=torch.float)
    # node_init是对应节点对应的embedding向量[sample_node,feature_node]
    node_init = create_node(df_X, node_mode)

    # 设置x张量为初始节点 
    x = torch.tensor(node_init, dtype=torch.float)
    y = torch.tensor(df_y, dtype=torch.float)
    
    # set seed to fix known/unknwon edges
    torch.manual_seed(seed)
    # 生成边在probability要求下 经过masked后得到train_edge_mask的索引向量(用于训练的边 有监督)
    train_edge_mask = get_known_mask(train_edge_prob, int(edge_attr.shape[0]/2))

    # 重复遮掩向量
    double_train_edge_mask = torch.cat((train_edge_mask, train_edge_mask), dim=0)

    # mask edges based on the generated train_edge_mask
    # train_edge_index is known, test_edge_index in unknwon, i.e. missing test_edge_index相当于就是缺失值 需要预测的数据
    
    # 注意double的原因 在edge_index中本身因为‘有向’ 相当于已经double过 此处的筛选mask自然要double 才能将一个边的正反两向都遮掩
    train_edge_index, train_edge_attr = mask_edge(edge_index, edge_attr, double_train_edge_mask, True)
    test_edge_index, test_edge_attr = mask_edge(edge_index, edge_attr, ~double_train_edge_mask, True)

    # def mask_edge(edge_index,edge_attr,mask,remove_edge):
    #   edge_index = edge_index.clone().detach()
    #   edge_attr = edge_attr.clone().detach() 
    #   if remove_edge:
    #       edge_index = edge_index[:,mask] mask是遮掩边的索引 因此在2*n的edge_index中是作为列筛选
    #       edge_attr = edge_attr[mask]
    #   else:
    #       edge_attr[~mask] = 0.
    #   return edge_index, edge_attr 

    train_labels = train_edge_attr[:int(train_edge_attr.shape[0]/2),0] # 只需要一半 train_edge_attr前后两半方向相反
    test_labels = test_edge_attr[:int(test_edge_attr.shape[0]/2),0]

    # mask the y-values during training, i.e. how we split the training and test sets
    train_y_mask = get_known_mask(train_y_prob, y.shape[0])
    test_y_mask = ~train_y_mask

    data = Data(x = x, y = y, edge_index = edge_index, edge_attr = edge_attr,
            train_y_mask = train_y_mask, test_y_mask = test_y_mask,
            train_edge_index = train_edge_index,train_edge_attr = train_edge_attr,
            train_edge_mask = train_edge_mask,train_labels=train_labels,
            test_edge_index = test_edge_index,test_edge_attr = test_edge_attr,
            test_edge_mask = ~train_edge_mask,test_labels = test_labels, 
            df_X = df_X,df_y = df_y,
            edge_attr_dim = train_edge_attr.shape[-1], # 边的维数
            user_num = df_X.shape[0]
            )
    
    # Data参数中所有有关edge_index的参数均为COO格式，即以上说明过了的edge_start和edge_finish组合成的edge_index 是2*edge_num的形式

    if split_sample_ratio > 0.:
        if split_by == 'y':
            sorted_y, sorted_y_index = torch.sort(torch.reshape(y,(-1,)))
        elif split_by == 'random':
            sorted_y_index = torch.randperm(y.shape[0])
        lower_y_index = sorted_y_index[:int(np.floor(y.shape[0]*split_sample_ratio))]
        higher_y_index = sorted_y_index[int(np.floor(y.shape[0]*split_sample_ratio)):]

        # here we don't split x, only split edge
        # train
        half_train_edge_index = train_edge_index[:,:int(train_edge_index.shape[1]/2)]
        lower_train_edge_mask = []
        for node_index in half_train_edge_index[0]:
            if node_index in lower_y_index:
                lower_train_edge_mask.append(True)
            else:
                lower_train_edge_mask.append(False)
        lower_train_edge_mask = torch.tensor(lower_train_edge_mask)
        double_lower_train_edge_mask = torch.cat((lower_train_edge_mask, lower_train_edge_mask), dim=0)
        
        lower_train_edge_index, lower_train_edge_attr = mask_edge(train_edge_index, train_edge_attr,
                                                double_lower_train_edge_mask, True)
        
        lower_train_labels = lower_train_edge_attr[:int(lower_train_edge_attr.shape[0]/2),0]
        
        higher_train_edge_index, higher_train_edge_attr = mask_edge(train_edge_index, train_edge_attr,
                                                ~double_lower_train_edge_mask, True)
        
        higher_train_labels = higher_train_edge_attr[:int(higher_train_edge_attr.shape[0]/2),0]

        # test
        half_test_edge_index = test_edge_index[:,:int(test_edge_index.shape[1]/2)]
        lower_test_edge_mask = []
        for node_index in half_test_edge_index[0]:
            if node_index in lower_y_index:
                lower_test_edge_mask.append(True)
            else:
                lower_test_edge_mask.append(False)
        lower_test_edge_mask = torch.tensor(lower_test_edge_mask)
        double_lower_test_edge_mask = torch.cat((lower_test_edge_mask, lower_test_edge_mask), dim=0)
        lower_test_edge_index, lower_test_edge_attr = mask_edge(test_edge_index, test_edge_attr,
                                                double_lower_test_edge_mask, True)
        lower_test_labels = lower_test_edge_attr[:int(lower_test_edge_attr.shape[0]/2),0]
        higher_test_edge_index, higher_test_edge_attr = mask_edge(test_edge_index, test_edge_attr,
                                                ~double_lower_test_edge_mask, True)
        higher_test_labels = higher_test_edge_attr[:int(higher_test_edge_attr.shape[0]/2),0]

        data.lower_y_index = lower_y_index
        data.higher_y_index = higher_y_index
        data.lower_train_edge_index = lower_train_edge_index
        data.lower_train_edge_attr = lower_train_edge_attr
        data.lower_train_labels = lower_train_labels
        data.higher_train_edge_index = higher_train_edge_index
        data.higher_train_edge_attr = higher_train_edge_attr
        data.higher_train_labels = higher_train_labels
        data.lower_test_edge_index = lower_test_edge_index
        data.lower_test_edge_attr = lower_test_edge_attr
        data.lower_test_labels = lower_train_labels
        data.higher_test_edge_index = higher_test_edge_index
        data.higher_test_edge_attr = higher_test_edge_attr
        data.higher_test_labels = higher_test_labels
        
    return data

def load_data(args): # abspath是去获取当前文件所在的绝对路径的
    uci_path = osp.dirname(osp.abspath(inspect.getfile(inspect.currentframe())))
    # 之后访问uci文件夹下的某个数据集
    df_np = np.loadtxt(uci_path+'/raw_data/{}/data/data.txt'.format(args.data))
    df_y = pd.DataFrame(df_np[:, -1:]) # df_y是从数据框的最后一列提取得来的
    df_X = pd.DataFrame(df_np[:, :-1]) # 取除了最后一列以外的数据框
    if not hasattr(args,'split_sample'):
        args.split_sample = 0
    data = get_data(df_X, df_y, args.node_mode, args.train_edge, args.split_sample, args.split_by, args.train_y, args.seed)
    return data


if __name__ == '__main__':
    dataframe_orin = pd.read_csv("D:/论文/Graph/GRAPE-master/GRAPE-master/uci/wine+quality/winequality-white.csv",sep = ';')
    dataframe = dataframe_orin.iloc[:10]
    print(dataframe.shape)
    Node = create_node(dataframe,0) # 红酒里面的样本只需要全1即可
    # print(Node)
    Edge = create_edge(dataframe)
    print(Edge) 
    # edge_index [1,1,1,2,2,2,3,4,5,3,4,5] 
    #          & [3,4,5,3,4,5,1,1,1,2,2,2] 生成了边矩阵
    Edge_attr = create_edge_attr(dataframe)
    print(Edge_attr) 
    edge_attr = torch.tensor(Edge_attr)
    print(edge_attr)
    # train_edge_mask 中的prob表示的是已知的边 
    # print(get_known_mask(0.7,int(edge_attr.shape[0]/2)))
    # data的属性中就有了
    # test_edge_attr 边测试集属性
    # test_edge_index  边测试集索引
    # train_edge_attr 边训练集属性
    # train_edge_index 边训练集索引
    
    # x_j的属性应当是从



    
