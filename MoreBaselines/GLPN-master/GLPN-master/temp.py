import numpy as np
import torch 
import os 
import zipfile


if (not os.path.isfile("D:/论文/Graph/GLPN-master/GLPN-master/data/metr/adj_mat.npy")
        or not os.path.isfile("D:/论文/Graph/GLPN-master/GLPN-master/data/metr/node_values.npy")):
    with zipfile.ZipFile("D:/论文/Graph/GLPN-master/GLPN-master/data/metr/METR-LA.zip", 'r') as zip_ref:
        zip_ref.extractall("D:/论文/Grape/GLPN-master/GLPN-master/data/metr/")

A = np.load("D:/论文/Grape/GLPN-master/GLPN-master/data/metr/adj_mat.npy")
X = np.load("D:/论文/Grape/GLPN-master/GLPN-master/data/metr/node_values.npy").transpose((1, 2, 0))
X = X.astype(np.float32)
# A是邻接矩阵 
print("{} max(x)={}".format('AA', np.max(X)))
print(A)

# 按分钟来 共有34272个时间步 但是这里是要建立全连接吗？
# 本质上是207个传感器 之后每个传感器
# 那么就是有207个节点 共有1515

data = np.loadtxt("D:/论文/Graph/Graph/edgeGNNsMaxsample/data/Concrete.txt")

data = data.transpose((1,0))
print(data.shape)
Ad = np.ones((data.shape[0],data.shape[0]))
print(1)
print(np.max(data))