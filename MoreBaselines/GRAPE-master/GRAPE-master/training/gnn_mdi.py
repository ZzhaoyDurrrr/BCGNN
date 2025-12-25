import numpy as np
import torch
import torch.nn.functional as F
import pickle
import pandas as pd

from models.gnn_model import get_gnn
from models.prediction_model import MLPNet
from uci.uci_data import create_edge, create_edge_attr, create_node
from utils.plot_utils import plot_curve, plot_sample
from utils.utils import build_optimizer, objectview, get_known_mask, mask_edge

# 整体的逻辑是：首先根据get_gnn定义一个GCN模型 得到若干个边和节点的embedding 之后作为输入传入MLP进行最终预测和分类
def train_gnn_mdi(data, args, log_path, device=torch.device('cpu')):
    model = get_gnn(data, args).to(device)
    if args.impute_hiddens == '':
        impute_hiddens = []
    else:
        impute_hiddens = list(map(int,args.impute_hiddens.split('_'))) # “64_32”表示有两个隐藏层 分别为64和32个节点 隐藏层之间用‘_’间隔
    if args.concat_states: # concat_states为1那么会将所有层的节点状态凭借起来输入
        input_dim = args.node_dim * len(model.convs) * 2
    else:
        input_dim = args.node_dim * 2
    if hasattr(args,'ce_loss') and args.ce_loss: # 是否为交叉熵 如果是交叉熵 那么输出维度为类别个数
        output_dim = len(data.class_values) # 如果是交叉熵那么是class_value的长度
    else:
        output_dim = 1 # 若不是交叉熵 说明不是类别变量 那么就是数值即可

    # 根据args设定最后一层之后的全连接层MLP 相当于之前都是一种‘特征提取’
    # 每一层通过信息聚合之后得到当前层的状态 之后输入到全连接层中得到不同边的Edge embedding、特征节点的Node embedding
    # 之后根据Edge embedding -- 在二部图中即为一个样本对应特征值 & Node embedding -- 在二部图中即为不同特征对应的向量 再输入到全连接层中
    
    impute_model = MLPNet(input_dim, output_dim, hidden_layer_sizes = impute_hiddens,
                          hidden_activation = args.impute_activation,
                          dropout = args.dropout).to(device)
    
    # MLP参数有impute_activation dropout hidden_layer_sizes

    if args.transfer_dir: # this ensures the valid mask is consistant
        load_path = './{}/test/{}/{}/'.format(args.domain,args.data,args.transfer_dir)
        print("loading fron {} with {}".format(load_path,args.transfer_extra))
        model = torch.load(load_path+'model'+args.transfer_extra+'.pt',map_location=device)
        impute_model = torch.load(load_path+'impute_model'+args.transfer_extra+'.pt',map_location=device)

    trainable_parameters = list(model.parameters()) + list(impute_model.parameters())

    print("total trainable_parameters: ",len(trainable_parameters))
    
    # build optimizer 是用来选择训练方式的 包括SGD ADAM在内的一些梯度下降方法
    scheduler, opt = build_optimizer(args, trainable_parameters)

    # train
    Train_loss = []
    Test_rmse = []
    Test_l1 = []
    Lr = []

    x = data.x.clone().detach().to(device) # 复制到GPU上
    # 是否要分隔训练集和测试集 split_sample=1时需要分割
    if hasattr(args,'split_sample') and args.split_sample > 0.:
        # clone
        if args.split_train:
            all_train_edge_index = data.lower_train_edge_index.clone().detach().to(device)
            all_train_edge_attr = data.lower_train_edge_attr.clone().detach().to(device)
            all_train_labels = data.lower_train_labels.clone().detach().to(device)
        else:
            all_train_edge_index = data.train_edge_index.clone().detach().to(device)
            all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
            all_train_labels = data.train_labels.clone().detach().to(device)
        # 提取data中的边标签train_label和test_label 除此之外还有train_edge_index和train_edge_attr
        if args.split_test:
            test_input_edge_index = data.higher_train_edge_index.clone().detach().to(device)
            test_input_edge_attr = data.higher_train_edge_attr.clone().detach().to(device)
        else:
            test_input_edge_index = data.train_edge_index.clone().detach().to(device)
            test_input_edge_attr = data.train_edge_attr.clone().detach().to(device)
        test_edge_index = data.higher_test_edge_index.clone().detach().to(device)
        test_edge_attr = data.higher_test_edge_attr.clone().detach().to(device)
        test_labels = data.higher_test_labels.clone().detach().to(device)
    else:
        all_train_edge_index = data.train_edge_index.clone().detach().to(device)
        all_train_edge_attr = data.train_edge_attr.clone().detach().to(device)
        all_train_labels = data.train_labels.clone().detach().to(device)
        # 以下两行操作是不会导致数据泄露的 因为是将test_input设置为了train中的边 当训练集中的比那
        # 测试集中的目标边是test_edge_index和test_edge_attr
        # 主要是因为GCN在前馈的时候需要除了目标边以外的其他边的信息，因此必须要有边的输入 此时这些边都不是目标边 不影响泛化能力
        test_input_edge_index = all_train_edge_index
        test_input_edge_attr = all_train_edge_attr
        test_edge_index = data.test_edge_index.clone().detach().to(device)
        test_edge_attr = data.test_edge_attr.clone().detach().to(device)
        test_labels = data.test_labels.clone().detach().to(device)
        
    if hasattr(data,'class_values'):
        class_values = data.class_values.clone().detach().to(device)

    if args.valid > 0.: # 如果valid>0 那么就需要遮掩一些边 作为验证集去做
        valid_mask = get_known_mask(args.valid, int(all_train_edge_attr.shape[0] / 2)).to(device)
        print("valid mask sum: ",torch.sum(valid_mask))
        train_labels = all_train_labels[~valid_mask]
        valid_labels = all_train_labels[valid_mask]
        double_valid_mask = torch.cat((valid_mask, valid_mask), dim=0)
        valid_edge_index, valid_edge_attr = mask_edge(all_train_edge_index, all_train_edge_attr, double_valid_mask, True)
        train_edge_index, train_edge_attr = mask_edge(all_train_edge_index, all_train_edge_attr, ~double_valid_mask, True)
        print("train edge num is {}, valid edge num is {}, test edge num is input {} output {}"
                .format(train_edge_attr.shape[0], valid_edge_attr.shape[0],test_input_edge_attr.shape[0], test_edge_attr.shape[0]))
        Valid_rmse = []
        Valid_l1 = []
        best_valid_rmse = np.inf
        best_valid_rmse_epoch = 0
        best_valid_l1 = np.inf
        best_valid_l1_epoch = 0
    else:
        train_edge_index, train_edge_attr, train_labels =\
             all_train_edge_index, all_train_edge_attr, all_train_labels
        print("train edge num is {}, test edge num is input {}, output {}"
                .format(train_edge_attr.shape[0],test_input_edge_attr.shape[0], test_edge_attr.shape[0]))
    if args.auto_known:
        args.known = float(all_train_labels.shape[0])/float(all_train_labels.shape[0]+test_labels.shape[0])
        print("auto calculating known is {}/{} = {:.3g}".format(all_train_labels.shape[0],all_train_labels.shape[0]+test_labels.shape[0],args.known))
    
    obj = dict()
    obj['args'] = args
    obj['outputs'] = dict()

    # 开始训练
    for epoch in range(args.epochs):
        model.train()
        impute_model.train()
        known_mask = get_known_mask(args.known, int(train_edge_attr.shape[0] / 2)).to(device)
        double_known_mask = torch.cat((known_mask, known_mask), dim=0)
        known_edge_index, known_edge_attr = mask_edge(train_edge_index, train_edge_attr, double_known_mask, True)
        
        # 梯度清零 开始一个epoch的训练
        opt.zero_grad()
        x_embd = model(x, known_edge_attr, known_edge_index) 
        
        # x_embed 是经过前向传播之后返回的新节点特征矩阵 
        pred = impute_model([x_embd[train_edge_index[0]], x_embd[train_edge_index[1]]])
        # 🔅🔅注意🔅🔅
        # 此处的pred是一个二维张量 在ce_loss的背景下pred矩阵的每一行是每条边的预测
        # 那么对pred张量取每一行中最大的那个值 会返回一个元组 包含张量列和索引列 我们取索引列
        if hasattr(args,'ce_loss') and args.ce_loss:
            pred_train = pred[:int(train_edge_attr.shape[0]/2)]
        else:
            pred_train = pred[:int(train_edge_attr.shape[0]/2),0]
        if args.loss_mode == 1:
            pred_train[known_mask] = train_labels[known_mask]
        label_train = train_labels # train_labels是真实值

        # 交叉熵一般是one-hot 并且边是类别关系---用交叉熵刻画Loss
        if hasattr(args,'ce_loss') and args.ce_loss: # 若有ce_loss那么是交叉熵
            loss = F.cross_entropy(pred_train,train_labels)
        else:
            loss = F.mse_loss(pred_train, label_train)
            
        loss.backward() # 反向传播 生成计算图 
        opt.step() # 梯度下降 更新参数
        train_loss = loss.item() # 获取loss

        if scheduler is not None:
            scheduler.step(epoch)
        for param_group in opt.param_groups:
            Lr.append(param_group['lr'])
        
        
        # 模型训练结束之后 进入评估模式 得到最后的预测值
        model.eval()
        impute_model.eval()
        with torch.no_grad(): # 关闭梯度计算 不需要保存计算图 此处目的其实是减少内存的占用 加快运算速度
            if args.valid > 0.:
                x_embd = model(x, train_edge_attr, train_edge_index)
                # 返回的是
                pred = impute_model([x_embd[valid_edge_index[0], :], x_embd[valid_edge_index[1], :]])
                if hasattr(args,'ce_loss') and args.ce_loss:
                    pred_valid = class_values[pred[:int(valid_edge_attr.shape[0] / 2)].max(1)[1]]
                    # 此处的pred是一个二维张量 在ce_loss的背景下pred矩阵的每一行是每条边的预测
                    # 那么对pred张量取每一行中最大的那个值 会返回一个元组 包含张量列和索引列 我们取索引列
                    # 其中每一个元素都是每行中最大的预测值 也就是当前边的预测类别 取[1]就是预测的结果（是整数，表示类别）
                    # 由此再将此索引列返回给class_value(应该是要把一个个整数转化为one-hot编码向量) 便于计算交叉熵
                    label_valid = class_values[valid_labels]
                # 是否被归一化 如果被归一化了 那么就需要乘以class
                elif hasattr(args,'norm_label') and args.norm_label:
                    pred_valid = pred[:int(valid_edge_attr.shape[0] / 2),0]
                    pred_valid = pred_valid * max(class_values)
                    label_valid = valid_labels
                    label_valid = label_valid * max(class_values)
                else:
                    pred_valid = pred[:int(valid_edge_attr.shape[0] / 2),0]
                    label_valid = valid_labels # 如果没有ce_loss 直接label_valid = valid_labels
                mse = F.mse_loss(pred_valid, label_valid)
                valid_rmse = np.sqrt(mse.item())
                l1 = F.l1_loss(pred_valid, label_valid)
                valid_l1 = l1.item()
                # 只要当前的验证集比之前优秀 就保存当前的L1和MSE 并且保留当前的model结果 model结果是重要的！
                if valid_l1 < best_valid_l1:
                    best_valid_l1 = valid_l1
                    best_valid_l1_epoch = epoch
                    if args.save_model:
                        torch.save(model, log_path + 'model_best_valid_l1.pt')
                        torch.save(impute_model, log_path + 'impute_model_best_valid_l1.pt')
                if valid_rmse < best_valid_rmse:
                    best_valid_rmse = valid_rmse
                    best_valid_rmse_epoch = epoch
                    if args.save_model:
                        torch.save(model, log_path + 'model_best_valid_rmse.pt')
                        torch.save(impute_model, log_path + 'impute_model_best_valid_rmse.pt')
                # 后面这个是用来画图的
                Valid_rmse.append(valid_rmse)
                Valid_l1.append(valid_l1)
            
            # 经过validation验证集之后 最后搞出测试集（最后一步才接触到测试集）
            x_embd = model(x, test_input_edge_attr, test_input_edge_index)
            pred = impute_model([x_embd[test_edge_index[0], :], x_embd[test_edge_index[1], :]])

            if hasattr(args,'ce_loss') and args.ce_loss:
                pred_test = class_values[pred[:int(test_edge_attr.shape[0] / 2)].max(1)[1]]
                label_test = class_values[test_labels]
            elif hasattr(args,'norm_label') and args.norm_label:
                pred_test = pred[:int(test_edge_attr.shape[0] / 2),0]
                pred_test = pred_test * max(class_values)
                label_test = test_labels
                label_test = label_test * max(class_values)
            else:
                pred_test = pred[:int(test_edge_attr.shape[0] / 2),0]
                label_test = test_labels
            
            mse = F.mse_loss(pred_test, label_test)
            test_rmse = np.sqrt(mse.item())
            l1 = F.l1_loss(pred_test, label_test)
            test_l1 = l1.item()
            if args.save_prediction:
                if epoch == best_valid_rmse_epoch:
                    obj['outputs']['best_valid_rmse_pred_test'] = pred_test.detach().cpu().numpy()
                if epoch == best_valid_l1_epoch:
                    obj['outputs']['best_valid_l1_pred_test'] = pred_test.detach().cpu().numpy()

            if args.mode == 'debug':
                torch.save(model, log_path + 'model_{}.pt'.format(epoch))
                torch.save(impute_model, log_path + 'impute_model_{}.pt'.format(epoch))
            Train_loss.append(train_loss)
            Test_rmse.append(test_rmse)
            Test_l1.append(test_l1)
            print('epoch: ', epoch)
            print('loss: ', train_loss)
            if args.valid > 0.:
                print('valid rmse: ', valid_rmse)
                print('valid l1: ', valid_l1)
            print('test rmse: ', test_rmse)
            print('test l1: ', test_l1)
    
    # 之后就是画loss图 

    pred_train = pred_train.detach().cpu().numpy()
    label_train = label_train.detach().cpu().numpy()
    pred_test = pred_test.detach().cpu().numpy()
    label_test = label_test.detach().cpu().numpy()

    obj['curves'] = dict() # obj就是被初始化为一个新的字典 用来存储train_loss valid_rmse valid_l1等等
    obj['curves']['train_loss'] = Train_loss
    if args.valid > 0.:
        obj['curves']['valid_rmse'] = Valid_rmse
        obj['curves']['valid_l1'] = Valid_l1
    obj['curves']['test_rmse'] = Test_rmse
    obj['curves']['test_l1'] = Test_l1
    obj['lr'] = Lr

    obj['outputs']['final_pred_train'] = pred_train
    obj['outputs']['label_train'] = label_train
    obj['outputs']['final_pred_test'] = pred_test
    obj['outputs']['label_test'] = label_test
    pickle.dump(obj, open(log_path + 'result.pkl', "wb"))

    if args.save_model:
        torch.save(model, log_path + 'model.pt')
        torch.save(impute_model, log_path + 'impute_model.pt')

    # obj = objectview(obj)
    plot_curve(obj['curves'], log_path+'curves.png',keys=None, 
                clip=True, label_min=True, label_end=True)
    plot_curve(obj, log_path+'lr.png',keys=['lr'], 
                clip=False, label_min=False, label_end=False)
    plot_sample(obj['outputs'], log_path+'outputs.png', 
                groups=[['final_pred_train','label_train'],
                        ['final_pred_test','label_test']
                        ], 
                num_points=20)
    if args.save_prediction and args.valid > 0.:
        plot_sample(obj['outputs'], log_path+'outputs_best_valid.png', 
                    groups=[['best_valid_rmse_pred_test','label_test'],
                            ['best_valid_l1_pred_test','label_test']
                            ], 
                    num_points=20)
    if args.valid > 0.:
        print("best valid rmse is {:.3g} at epoch {}".format(best_valid_rmse,best_valid_rmse_epoch))
        print("best valid l1 is {:.3g} at epoch {}".format(best_valid_l1,best_valid_l1_epoch))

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
    # print(Edge_attr) Edge_index是关键
    edge_attr = torch.tensor(Edge_attr)
    # train_edge_mask 中的prob表示的是已知的边 
    # print(get_known_mask(0.7,int(edge_attr.shape[0]/2)))
    # data的属性中就有了
    # test_edge_attr 边测试集属性
    # test_edge_index  边测试集索引
    # train_edge_attr 边训练集属性
    # train_edge_index 边训练集索引

