import numpy as np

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
            
    return edge_start_infeature_new,edge_end_infeature_new
    
def create_edge_attr_infeature(df_cor):  
    nrow, ncol = df_cor.shape
    edge_attr_infeat = []
    for i in range(nrow):
        for j in range(0, ncol):
            if i==j:
                continue
            else:
                edge_attr_infeat.append([float(df_cor[i, j])])
    edge_attr_infeature = edge_attr_infeat + edge_attr_infeat
    return edge_attr_infeature


if __name__ == '__main__':
    dataframe = np.zeros((4,3))
    dataframe_cor = np.array([[1,0.2,0.3],
                             [0.2,1,0.4],
                             [0.3,0.4,1]])
    edge_start_infeature, edge_end_infeature = create_edge_infeature_new(dataframe)
    cor_edge = create_edge_attr_infeature(dataframe_cor)
    print(cor_edge)
    print(edge_start_infeature,edge_end_infeature)


    


