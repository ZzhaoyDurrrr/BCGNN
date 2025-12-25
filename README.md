Enhancing Missing Data Imputation through Combined Bipartite Graph and Complete Directed Graph
===============================================================================


About
-----

This repository is the official **PyTorch** implementation of the paper
"**Enhancing Missing Data Imputation through Combined Bipartite Graph and
Complete Directed Graph**". We propose **BCGNN** for missing data tasks.
BCGNN achieves superior performance over state-of-the-art methods on
feature imputation under various missing mechanisms and missing rates.

Installation
------------

Example conda environment and dependencies:

```bash
conda create --name BCGNN python=3.7.16
conda activate BCGNN

pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.12.1 \
	--extra-index-url https://download.pytorch.org/whl/cu117
pip install torch-geometric
pip install -r requirements.txt
```

If you use a different CUDA version or CPU-only PyTorch, please
adjust the PyTorch installation command accordingly.

Feature imputation experiments
------------------------------

To train and evaluate feature imputation on different datasets under
different missing mechanisms and missing ratios:

```bash
# Datasets: Concrete, Energy, Cancer, Power, Protein, Wine, Yacht
python main_train_edge.py --data concrete \
	--model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' \
	--known 0.7 --miss_type MCAR --epoch 20000

python main_train_edge.py --data concrete \
	--model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' \
	--known 0.3 --miss_type MAR --mar_mode 1 --epoch 20000

python main_train_edge.py --data concrete \
	--model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' \
	--known 0.5 --miss_type MNAR --mnar_mode 1 --epoch 20000
```

Label prediction experiments
----------------------------

To train and evaluate label prediction on different datasets:

```bash
# Datasets: Concrete, Energy, Cancer, Power, Protein, Wine, Yacht
python main_train_y_edge.py --data concrete_y \
	--model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' \
	--known 0.7 --miss_type MCAR --epoch 10000

python main_train_y_edge.py --data concrete_y \
	--model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' \
	--known 0.3 --miss_type MAR --mar_mode 1 --epoch 10000

python main_train_y_edge.py --data concrete_y \
	--model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' \
	--known 0.5 --miss_type MNAR --mnar_mode 1 --epoch 10000
```

Datasets and scalability
------------------------

In our main experiments, we employ UCI datasets as widely used
benchmarks for imputation methods. These datasets contain both
discrete and continuous attributes and cover a broad range of data
scales. BCGNN also scales to matrix completion tasks on datasets with
thousands of features.

We further evaluate BCGNN on larger datasets including Flixster
(2,956 features), Douban (3,000 features), and Yahoo (1,363
features). These datasets contain only discrete values and represent
large, low-rank sparse matrices. When the number of observed features
is very large, modeling the full dependency structure among feature
nodes can be computationally expensive and parameter-heavy. To address
this, we introduce an adaptive variant, **BCGNN-Shared**, which shares
additive element-wise attention weight matrices across different
features (in contrast to the standard BCGNN, where each feature has
its own weight matrix).

Experiments show that BCGNN-Shared achieves similar feature
imputation performance to BCGNN on these low-rank sparse datasets,
while significantly improving training and inference speed.

Installation
------------

```
conda create --name BCGNN python=3.7.16
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu117
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu117
pip install torch-geometric
pip install -r requirements.txt
```

Experiment
------

To train and evaluate feature imputation on different datasets under different missing mechnisms and missing ratios:

```bash
# Dataset: Concrete, Energy, Cancer, Power, Protein, Wine, Yacht
python main_train_edge.py --data concrete --model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' --known 0.7 --miss_type MCAR --epoch 20000
python main_train_edge.py --data concrete --model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' --known 0.3 --miss_type MAR --mar_mode 1 --epoch 20000
python main_train_edge.py --data concrete --model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' --known 0.5 --miss_type MNAR --mnar_mode 1 --epoch 20000
```



To train and evaluate label prediction on different datasets:

```bash
# Dataset: Concrete, Energy, Cancer, Power, Protein, Wine, Yacht
python main_train_edge_y.py --data concrete_y --model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' --known 0.7 --miss_type MCAR --epoch 10000
python main_train_edge.py --data concrete --model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' --known 0.3 --miss_type MAR --mar_mode 1 --epoch 10000
python main_train_edge.py --data concrete --model_types 'UBCGNN_UBCGNN_UBCGNN' --aggr 'mean' --known 0.5 --miss_type MNAR --mnar_mode 1 --epoch 10000
```





In our principal experiments, we employ the UCI datasets due to their widespread utilization as benchmarking standards for imputation methods, featuring both discrete and continuous attributes, along with a diverse range of data scales. BCGNN is also adept at scaling to matrix completion tasks within datasets comprising thousands of features. Extensive evaluations of BCGNN are conducted on larger datasets, including Flixster (2,956 features), Douban (3,000 features), and Yahoo (1,363 features), all characterized by only having discrete values and representing large, low-rank sparse matrices. It is noteworthy that when the number of observed features is particularly high, the interdependence structure among feature nodes tends to demand extensive computational time and a vast number of parameters. To address this issue, BCGNN has evolved an adaptive variant, BCGNN-Shared, which entails sharing the additive element-wise attention weight matrices across different features (as opposed to the standard BCGNN, where one weight matrix corresponds to one feature). Experimental results indicate that such a sharing strategy marginally impacts the model's feature imputation performance on these low-rank sparse datasets, but obtains significantly faster execution speeds.

We compare BCGNN against four GNN-based methods: GRAPE, GC-MC, IGMC,
and GLPN. On Flixster, Douban, and Yahoo, BCGNN attains slightly
better or comparable accuracy to GRAPE, while being faster due to the
use of sign indicators that often evaluate to zero on large sparse
matrices. These results demonstrate BCGNN's capability to impute
sparse matrices with purely discrete features.

