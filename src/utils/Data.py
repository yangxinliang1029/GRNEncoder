import pandas as pd
import numpy as np
import dgl
import torch

from numpy.random import shuffle
from .DeepProfile import apply_deepprofile_reduction
from torch_geometric.data import Data
import networkx as nx
import multiprocessing as mp
import random
from module import build_motif_adjs




def sc_parser(exp_file, typ_file):
    """
    :param exp_file: the file path of an expression file.
    :param typ_file: the file path of a topology file.
    :return:
        features: (numpy.array) It contains a feature matrix (2D).
        src_nodes: (numpy.array) It contains the index of all source nodes.
        dst_nodes: (numpy.array) It contains the index of all destination nodes.
        gene_frame: (pandas.DataFrame) It indices the index of genes.
    """
    exp_frame = pd.read_csv(exp_file, index_col=0, header=0)
    features = exp_frame.to_numpy(dtype=float)
    n_gene = features.shape[0]
    gene_frame = pd.DataFrame(
        {
            'gene_ids': [i for i in range(n_gene)],
            'gene_name': list(exp_frame.index)
        }
    )

    gene_frame.set_index(['gene_name'], inplace=True)
    src_nodes, dst_nodes = [], []
    net_frame = pd.read_csv(typ_file, header=0)

    for r in net_frame.itertuples():
        src_nodes.append(gene_frame.gene_ids[r[1]])
        dst_nodes.append(gene_frame.gene_ids[r[2]])

    src_nodes = np.array(src_nodes, dtype=int)
    dst_nodes = np.array(dst_nodes, dtype=int)

    return features, src_nodes, dst_nodes, gene_frame


class Preprocessor(object):
    def __init__(self, exp_file, tpy_file, ratio=None):
        super(Preprocessor, self).__init__()

        if ratio is None:
            ratio = [0.6, 0.4]
        if not isinstance(ratio, list):
            raise Exception('g must be a list')

        self.ratio = ratio
        self.exp, self.src_nodes, self.dst_nodes = None, None, None
        self.g, self.train_edge, self.test_edge, self.train_graph, self.test_graph = None, None, None, None, None,

        self.exp, self.src_nodes, self.dst_nodes, self.gene_frame = sc_parser(exp_file, tpy_file)
        self.tpy = np.array(list(zip(self.src_nodes, self.dst_nodes)), dtype=int)
        self.num_edge = self.tpy.shape[0]
        self.num_gene = self.exp.shape[0]

        self.exp = torch.from_numpy(self.exp).to(torch.float32)
        self.src_nodes = torch.from_numpy(self.src_nodes).to(torch.int64)
        self.dst_nodes = torch.from_numpy(self.dst_nodes).to(torch.int64)

        self.__init_exp_and_tpy()

    def __init_exp_and_tpy(self):
        self.g = dgl.graph((self.src_nodes, self.dst_nodes), num_nodes=self.num_gene, idtype=torch.int64)
        self.g.ndata['feature'] = self.exp

        num_train = int(np.floor(self.tpy.shape[0] * self.ratio[0]))
        np.random.shuffle(self.tpy)
        self.train_edge = self.tpy[: num_train]
        self.test_edge = self.tpy[num_train:]
        self.train_edge = list(zip(*list(self.train_edge)))
        train_src_node_idx = torch.tensor(self.train_edge[0], dtype=torch.int64)
        train_dst_node_idx = torch.tensor(self.train_edge[1], dtype=torch.int64)
        self.test_edge = list(zip(*list(self.test_edge)))
        test_src_node_idx = torch.tensor(self.test_edge[0], dtype=torch.int64)
        test_dst_node_idx = torch.tensor(self.test_edge[1], dtype=torch.int64)

        self.train_graph = dgl.graph(
            (train_src_node_idx, train_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
        )
        self.train_graph.ndata['feature'] = self.exp
        self.test_graph = dgl.graph(
            (test_src_node_idx, test_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
        )
        self.test_graph.ndata['feature'] = self.exp

    def generate_test_data(self, ratio):
        # obtain the index of false edges
        all_edges = self.g.adjacency_matrix().to_dense().view(-1)
        all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
        # obtain the index of true edges included in test graph
        test_edges = self.test_graph.adjacency_matrix().to_dense().view(-1)
        test_true_edge_idx = torch.nonzero(test_edges).reshape(1, -1).squeeze(dim=0)
        # initial positive and negative samples
        positive_size = test_true_edge_idx.shape[0]
        negative_size = ratio * positive_size
        # reindex the index of false edges
        neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
        shuffle(neg_sample_idx)
        neg_sample_idx = torch.tensor(neg_sample_idx[0: negative_size], dtype=torch.int64)
        # re-obtain label combined true and false edge.
        test_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
        test_false_edge = torch.gather(all_edges, index=test_false_edge_idx, dim=0)
        test_true_edge = torch.gather(test_edges, index=test_true_edge_idx, dim=0)
        label = torch.cat([test_true_edge, test_false_edge], dim=0)

        return test_true_edge_idx, test_false_edge_idx, label

    # def generate_validation_data(self):
    #     # obtain the index of false edges
    #     all_edges = self.g.adjacency_matrix().to_dense().view(-1)
    #     all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
    #
    #     # obtain the index of true edges included in test graph
    #     val_edges = self.train_graph.adjacency_matrix().to_dense().view(-1)
    #     val_true_edge_idx = torch.nonzero(val_edges).reshape(1, -1).squeeze(dim=0)
    #     # initial positive and negative samples
    #     positive_size = val_edges.shape[0]
    #     negative_size = positive_size
    #
    #     #reindex the index of true edges
    #     pos_sample_idx = np.arange(0, val_true_edge_idx.shape[0], 1)
    #     shuffle(pos_sample_idx)
    #     pos_sample_idx = torch.tensor(pos_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
    #
    #     # reindex the index of false edges
    #     neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
    #     shuffle(neg_sample_idx)
    #     neg_sample_idx = torch.tensor(neg_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
    #
    #     # re-obtain label combined true and false edge.
    #     val_pos_edge_idx = torch.gather(val_true_edge_idx, index=pos_sample_idx, dim=0)
    #     val_true_edge = torch.gather(val_edges, index=val_pos_edge_idx, dim=0)
    #     val_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
    #     val_false_edge = torch.gather(all_edges, index=val_false_edge_idx, dim=0)
    #     label = torch.cat([val_true_edge, val_false_edge], dim=0)
    #
    #     return val_true_edge_idx, val_false_edge_idx, label




# 匹配数据 实验pgnn
class Preprocessor_1(object):
    def __init__(self, exp_file, tpy_file, ratio=None):
        super(Preprocessor_1, self).__init__()

        if ratio is None:
            ratio = [0.6, 0.4]
        if not isinstance(ratio, list):
            raise Exception('g must be a list')

        self.ratio = ratio
        self.exp, self.src_nodes, self.dst_nodes = None, None, None
        self.g, self.train_edge, self.test_edge, self.train_graph, self.test_graph = None, None, None, None, None,

        self.exp, self.src_nodes, self.dst_nodes, self.gene_frame = sc_parser(exp_file, tpy_file)
        self.tpy = np.array(list(zip(self.src_nodes, self.dst_nodes)), dtype=int)
        self.num_edge = self.tpy.shape[0]
        self.num_gene = self.exp.shape[0]

        self.exp = torch.from_numpy(self.exp).to(torch.float32)
        self.src_nodes = torch.from_numpy(self.src_nodes).to(torch.int64)
        self.dst_nodes = torch.from_numpy(self.dst_nodes).to(torch.int64)

        self.__init_exp_and_tpy()

    def __init_exp_and_tpy(self):
        self.g = dgl.graph((self.src_nodes, self.dst_nodes), num_nodes=self.num_gene, idtype=torch.int64)
        self.g.ndata['feature'] = self.exp

        num_train = int(np.floor(self.tpy.shape[0] * self.ratio[0]))
        np.random.shuffle(self.tpy)
        self.train_edge = self.tpy[: num_train]
        train_edge = self.train_edge  #
        self.test_edge = self.tpy[num_train:]
        test_edge = self.test_edge
        self.train_edge = list(zip(*list(self.train_edge)))
        train_src_node_idx = torch.tensor(self.train_edge[0], dtype=torch.int64)
        train_dst_node_idx = torch.tensor(self.train_edge[1], dtype=torch.int64)
        self.test_edge = list(zip(*list(self.test_edge)))
        test_src_node_idx = torch.tensor(self.test_edge[0], dtype=torch.int64)
        test_dst_node_idx = torch.tensor(self.test_edge[1], dtype=torch.int64)

        # 为pgnn输入数据
        train_data = Data(x=self.exp, edge_index=train_edge.T)
        train_data.num_nodes = self.num_gene
        dists_removed = precompute_dist_data(train_data.edge_index, train_data.num_nodes,
                                             approximate=-1)  # 按照原论文给定参数 后续你可以自己设置
        train_data.dists = torch.from_numpy(dists_removed).float()
        #train_data.edge_index = torch.from_numpy(train_data.edge_index).long()
        train_data.edge_index = torch.from_numpy(duplicate_edges(train_data.edge_index)).long()
        preselect_anchor(train_data, layer_num=3, anchor_num=64, device='cpu')  # 需要调试

        test_data = Data(x=self.exp, edge_index=test_edge.T)
        test_data.num_nodes = self.num_gene
        dists_removed = precompute_dist_data(test_data.edge_index, test_data.num_nodes,
                                             approximate=-1)  # 按照原论文给定参数 后续你可以自己设置
        test_data.dists = torch.from_numpy(dists_removed).float()
        test_data.edge_index = torch.from_numpy(duplicate_edges(test_data.edge_index)).long()

        preselect_anchor(test_data, layer_num=3, anchor_num=64, device='cpu')  # 需要调试

        self.train_graph = dgl.graph(
            (train_src_node_idx, train_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
        )
        self.train_graph.ndata['feature'] = self.exp
        self.train_graph.ndata['dists_max'] = train_data.dists_max
        self.train_graph.ndata['dists_argmax'] = train_data.dists_argmax
        self.test_graph = dgl.graph(
            (test_src_node_idx, test_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
        )
        self.test_graph.ndata['feature'] = self.exp
        self.train_graph.ndata['dists_max'] = test_data.dists_max
        self.train_graph.ndata['dists_argmax'] = test_data.dists_argmax

    def generate_test_data(self, ratio):
        # obtain the index of false edges
        all_edges = self.g.adjacency_matrix().to_dense().view(-1)
        all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
        # obtain the index of true edges included in test graph
        test_edges = self.test_graph.adjacency_matrix().to_dense().view(-1)
        test_true_edge_idx = torch.nonzero(test_edges).reshape(1, -1).squeeze(dim=0)
        # initial positive and negative samples
        positive_size = test_true_edge_idx.shape[0]
        negative_size = ratio * positive_size
        # reindex the index of false edges
        neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
        shuffle(neg_sample_idx)
        neg_sample_idx = torch.tensor(neg_sample_idx[0: negative_size], dtype=torch.int64)
        # re-obtain label combined true and false edge.
        test_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
        test_false_edge = torch.gather(all_edges, index=test_false_edge_idx, dim=0)
        test_true_edge = torch.gather(test_edges, index=test_true_edge_idx, dim=0)
        label = torch.cat([test_true_edge, test_false_edge], dim=0)

        return test_true_edge_idx, test_false_edge_idx, label

    # def generate_validation_data(self):
    #     # obtain the index of false edges
    #     all_edges = self.g.adjacency_matrix().to_dense().view(-1)
    #     all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
    #
    #     # obtain the index of true edges included in test graph
    #     val_edges = self.train_graph.adjacency_matrix().to_dense().view(-1)
    #     val_true_edge_idx = torch.nonzero(val_edges).reshape(1, -1).squeeze(dim=0)
    #     # initial positive and negative samples
    #     positive_size = val_edges.shape[0]
    #     negative_size = positive_size
    #
    #     #reindex the index of true edges
    #     pos_sample_idx = np.arange(0, val_true_edge_idx.shape[0], 1)
    #     shuffle(pos_sample_idx)
    #     pos_sample_idx = torch.tensor(pos_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
    #
    #     # reindex the index of false edges
    #     neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
    #     shuffle(neg_sample_idx)
    #     neg_sample_idx = torch.tensor(neg_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
    #
    #     # re-obtain label combined true and false edge.
    #     val_pos_edge_idx = torch.gather(val_true_edge_idx, index=pos_sample_idx, dim=0)
    #     val_true_edge = torch.gather(val_edges, index=val_pos_edge_idx, dim=0)
    #     val_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
    #     val_false_edge = torch.gather(all_edges, index=val_false_edge_idx, dim=0)
    #     label = torch.cat([val_true_edge, val_false_edge], dim=0)
    #
    #     return val_true_edge_idx, val_false_edge_idx, label
class Preprocessor_2(object):
    #def __init__(self, exp_file, tpy_file, ratio=None):
    def __init__(self, exp_file, tpy_file, ratio=None, use_deepprofile=False,
                     latent_dim=100, hidden_dims=[512, 256, 128], deepprofile_epochs=100):
        super(Preprocessor_2, self).__init__()

        if ratio is None:
            ratio = [0.6, 0.4]
        if not isinstance(ratio, list):
            raise Exception('g must be a list')

        self.ratio = ratio
        self.use_deepprofile = use_deepprofile
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.deepprofile_epochs = deepprofile_epochs
        self.exp, self.src_nodes, self.dst_nodes = None, None, None
        self.g, self.train_edge, self.test_edge, self.train_graph, self.test_graph = None, None, None, None, None,

        self.exp, self.src_nodes, self.dst_nodes, self.gene_frame = sc_parser(exp_file, tpy_file)
        if self.use_deepprofile:
            print(f"应用DeepProfile降维，原始维度: {self.exp.shape[1]}, 目标维度: {self.latent_dim}")
            self.exp, self.deepprofile_model = apply_deepprofile_reduction(
                self.exp,
                latent_dim=self.latent_dim,
                hidden_dims=self.hidden_dims,
                epochs=self.deepprofile_epochs
            )
            print(f"DeepProfile降维完成，新维度: {self.exp.shape}")

        self.tpy = np.array(list(zip(self.src_nodes, self.dst_nodes)), dtype=int)
        self.num_edge = self.tpy.shape[0]
        self.num_gene = self.exp.shape[0]

        self.exp = torch.from_numpy(self.exp).to(torch.float32)
        self.src_nodes = torch.from_numpy(self.src_nodes).to(torch.int64)
        self.dst_nodes = torch.from_numpy(self.dst_nodes).to(torch.int64)

        self.__init_exp_and_tpy()
        # 生成motif邻接矩阵
        self.motif_adjs = build_motif_adjs(self.g)#加了motif后的
        # 可选：放到GPU
        for k in self.motif_adjs:
             self.motif_adjs[k] = self.motif_adjs[k].to(self.exp.device)#加了motif后的

    def __init_exp_and_tpy(self):
        self.g = dgl.graph((self.src_nodes, self.dst_nodes), num_nodes=self.num_gene, idtype=torch.int64)
        self.g.ndata['feature'] = self.exp

        num_train = int(np.floor(self.tpy.shape[0] * self.ratio[0]))
        np.random.shuffle(self.tpy)
        self.train_edge = self.tpy[: num_train]
        train_edge = self.train_edge  #
        self.test_edge = self.tpy[num_train:]
        test_edge = self.test_edge
        self.train_edge = list(zip(*list(self.train_edge)))
        train_src_node_idx = torch.tensor(self.train_edge[0], dtype=torch.int64)
        train_dst_node_idx = torch.tensor(self.train_edge[1], dtype=torch.int64)
        self.test_edge = list(zip(*list(self.test_edge)))
        test_src_node_idx = torch.tensor(self.test_edge[0], dtype=torch.int64)
        test_dst_node_idx = torch.tensor(self.test_edge[1], dtype=torch.int64)

        # 为pgnn输入数据
        train_data = Data(x=self.exp, edge_index=train_edge.T)
        train_data.num_nodes = self.num_gene
        dists_removed = precompute_dist_data(train_data.edge_index, train_data.num_nodes,
                                             approximate=-1)  # 按照原论文给定参数 后续你可以自己设置
        train_data.dists = torch.from_numpy(dists_removed).float()
        #train_data.edge_index = torch.from_numpy(train_data.edge_index).long()
        train_data.edge_index = torch.from_numpy(duplicate_edges(train_data.edge_index)).long()
        preselect_anchor(train_data, layer_num=3, anchor_num=64, device='cpu')  # 需要调试

        test_data = Data(x=self.exp, edge_index=test_edge.T)
        test_data.num_nodes = self.num_gene
        dists_removed = precompute_dist_data(test_data.edge_index, test_data.num_nodes,
                                             approximate=-1)  # 按照原论文给定参数 后续你可以自己设置
        test_data.dists = torch.from_numpy(dists_removed).float()
        test_data.edge_index = torch.from_numpy(duplicate_edges(test_data.edge_index)).long()

        preselect_anchor(test_data, layer_num=3, anchor_num=64, device='cpu')  # 需要调试

        self.train_graph = dgl.graph(
            (train_src_node_idx, train_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
        )
        self.train_graph.ndata['feature'] = self.exp
        self.train_graph.ndata['dists_max'] = train_data.dists_max
        self.train_graph.ndata['dists_argmax'] = train_data.dists_argmax
        self.test_graph = dgl.graph(
            (test_src_node_idx, test_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
        )
        self.test_graph.ndata['feature'] = self.exp
        self.test_graph.ndata['dists_max'] = test_data.dists_max
        self.test_graph.ndata['dists_argmax'] = test_data.dists_argmax

    def generate_test_data(self, ratio):
        # obtain the index of false edges
        all_edges = self.g.adjacency_matrix().to_dense().view(-1)
        all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
        # obtain the index of true edges included in test graph
        test_edges = self.test_graph.adjacency_matrix().to_dense().view(-1)
        test_true_edge_idx = torch.nonzero(test_edges).reshape(1, -1).squeeze(dim=0)
        # initial positive and negative samples
        positive_size = test_true_edge_idx.shape[0]
        negative_size = ratio * positive_size
        # reindex the index of false edges
        neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
        shuffle(neg_sample_idx)
        neg_sample_idx = torch.tensor(neg_sample_idx[0: negative_size], dtype=torch.int64)
        # re-obtain label combined true and false edge.
        test_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
        test_false_edge = torch.gather(all_edges, index=test_false_edge_idx, dim=0)
        test_true_edge = torch.gather(test_edges, index=test_true_edge_idx, dim=0)
        label = torch.cat([test_true_edge, test_false_edge], dim=0)

        return test_true_edge_idx, test_false_edge_idx, label

    # def generate_validation_data(self):
    #     # obtain the index of false edges
    #     all_edges = self.g.adjacency_matrix().to_dense().view(-1)
    #     all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
    #
    #     # obtain the index of true edges included in test graph
    #     val_edges = self.train_graph.adjacency_matrix().to_dense().view(-1)
    #     val_true_edge_idx = torch.nonzero(val_edges).reshape(1, -1).squeeze(dim=0)
    #     # initial positive and negative samples
    #     positive_size = val_edges.shape[0]
    #     negative_size = positive_size
    #
    #     #reindex the index of true edges
    #     pos_sample_idx = np.arange(0, val_true_edge_idx.shape[0], 1)
    #     shuffle(pos_sample_idx)
    #     pos_sample_idx = torch.tensor(pos_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
    #
    #     # reindex the index of false edges
    #     neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
    #     shuffle(neg_sample_idx)
    #     neg_sample_idx = torch.tensor(neg_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
    #
    #     # re-obtain label combined true and false edge.
    #     val_pos_edge_idx = torch.gather(val_true_edge_idx, index=pos_sample_idx, dim=0)
    #     val_true_edge = torch.gather(val_edges, index=val_pos_edge_idx, dim=0)
    #     val_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
    #     val_false_edge = torch.gather(all_edges, index=val_false_edge_idx, dim=0)
    #     label = torch.cat([val_true_edge, val_false_edge], dim=0)
    #
    #     return val_true_edge_idx, val_false_edge_idx, label
# class Preprocessor_2(object):
#     #def __init__(self, exp_file, tpy_file, ratio=None):
#     def __init__(self, exp_file, tpy_file, ratio=None, use_deepprofile=True,
#                      latent_dim=200, hidden_dims=[512, 256, 128], deepprofile_epochs=100):
#         super(Preprocessor_2, self).__init__()
#
#         if ratio is None:
#             ratio = [0.6, 0.4]
#         if not isinstance(ratio, list):
#             raise Exception('g must be a list')
#
#         self.ratio = ratio
#         self.use_deepprofile = use_deepprofile
#         self.latent_dim = latent_dim
#         self.hidden_dims = hidden_dims
#         self.deepprofile_epochs = deepprofile_epochs
#         self.exp, self.src_nodes, self.dst_nodes = None, None, None
#         self.g, self.train_edge, self.test_edge, self.train_graph, self.test_graph = None, None, None, None, None,
#
#         self.exp, self.src_nodes, self.dst_nodes, self.gene_frame = sc_parser(exp_file, tpy_file)
#         if self.use_deepprofile:
#             print(f"应用DeepProfile降维，原始维度: {self.exp.shape[1]}, 目标维度: {self.latent_dim}")
#             self.exp, self.deepprofile_model = apply_deepprofile_reduction(
#                 self.exp,
#                 latent_dim=self.latent_dim,
#                 hidden_dims=self.hidden_dims,
#                 epochs=self.deepprofile_epochs
#             )
#             print(f"DeepProfile降维完成，新维度: {self.exp.shape}")
#
#         self.tpy = np.array(list(zip(self.src_nodes, self.dst_nodes)), dtype=int)
#         self.num_edge = self.tpy.shape[0]
#         self.num_gene = self.exp.shape[0]
#
#         self.exp = torch.from_numpy(self.exp).to(torch.float32)
#         self.src_nodes = torch.from_numpy(self.src_nodes).to(torch.int64)
#         self.dst_nodes = torch.from_numpy(self.dst_nodes).to(torch.int64)
#
#         self.__init_exp_and_tpy()
#         # 生成motif邻接矩阵
#         self.motif_adjs = build_motif_adjs(self.g)#加了motif后的
#         # 可选：放到GPU
#         for k in self.motif_adjs:
#              self.motif_adjs[k] = self.motif_adjs[k].to(self.exp.device)#加了motif后的
#
#     def __init_exp_and_tpy(self):
#         # 计算实际需要的节点数量（最大节点ID+1）
#         max_node_id = max(self.src_nodes.max().item(), self.dst_nodes.max().item())
#         actual_num_nodes = max(self.num_gene, max_node_id + 1)
#
#         # 如果实际节点数大于当前设置的节点数，需要扩展特征矩阵
#         if actual_num_nodes > self.num_gene:
#             print(f"警告: 扩展节点数量从 {self.num_gene} 到 {actual_num_nodes}")
#             # 创建新的特征矩阵，新增节点的特征设为0
#             new_exp = torch.zeros((actual_num_nodes, self.exp.shape[1]), dtype=self.exp.dtype)
#             new_exp[:self.num_gene] = self.exp
#             self.exp = new_exp
#             self.num_gene = actual_num_nodes
#
#         # 使用正确的节点数量创建图
#         self.g = dgl.graph((self.src_nodes, self.dst_nodes), num_nodes=self.num_gene, idtype=torch.int64)
#         self.g.ndata['feature'] = self.exp
#
#         # 其余代码保持不变...
#         num_train = int(np.floor(self.tpy.shape[0] * self.ratio[0]))
#         np.random.shuffle(self.tpy)
#         self.train_edge = self.tpy[: num_train]
#         train_edge = self.train_edge  #
#         self.test_edge = self.tpy[num_train:]
#         test_edge = self.test_edge
#         self.train_edge = list(zip(*list(self.train_edge)))
#         train_src_node_idx = torch.tensor(self.train_edge[0], dtype=torch.int64)
#         train_dst_node_idx = torch.tensor(self.train_edge[1], dtype=torch.int64)
#         self.test_edge = list(zip(*list(self.test_edge)))
#         test_src_node_idx = torch.tensor(self.test_edge[0], dtype=torch.int64)
#         test_dst_node_idx = torch.tensor(self.test_edge[1], dtype=torch.int64)
#
#         # 为pgnn输入数据
#         train_data = Data(x=self.exp, edge_index=train_edge.T)
#         train_data.num_nodes = self.num_gene
#         dists_removed = precompute_dist_data(train_data.edge_index, train_data.num_nodes,
#                                              approximate=-1)  # 按照原论文给定参数 后续你可以自己设置
#         train_data.dists = torch.from_numpy(dists_removed).float()
#         train_data.edge_index = torch.from_numpy(duplicate_edges(train_data.edge_index)).long()
#         preselect_anchor(train_data, layer_num=3, anchor_num=64, device='cpu')  # 需要调试
#
#         test_data = Data(x=self.exp, edge_index=test_edge.T)
#         test_data.num_nodes = self.num_gene
#         dists_removed = precompute_dist_data(test_data.edge_index, test_data.num_nodes,
#                                              approximate=-1)  # 按照原论文给定参数 后续你可以自己设置
#         test_data.dists = torch.from_numpy(dists_removed).float()
#         test_data.edge_index = torch.from_numpy(duplicate_edges(test_data.edge_index)).long()
#
#         preselect_anchor(test_data, layer_num=3, anchor_num=64, device='cpu')  # 需要调试
#
#         # 使用正确的节点数量创建训练和测试图
#         self.train_graph = dgl.graph(
#             (train_src_node_idx, train_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
#         )
#         self.train_graph.ndata['feature'] = self.exp
#         self.train_graph.ndata['dists_max'] = train_data.dists_max
#         self.train_graph.ndata['dists_argmax'] = train_data.dists_argmax
#
#         self.test_graph = dgl.graph(
#             (test_src_node_idx, test_dst_node_idx), num_nodes=self.num_gene, idtype=torch.int64
#         )
#         self.test_graph.ndata['feature'] = self.exp
#         # 这里应该是test_data而不是train_data
#         self.test_graph.ndata['dists_max'] = test_data.dists_max
#         self.test_graph.ndata['dists_argmax'] = test_data.dists_argmax
#
#     def generate_test_data(self, ratio):
#         # obtain the index of false edges
#         all_edges = self.g.adjacency_matrix().to_dense().view(-1)
#         all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
#         # obtain the index of true edges included in test graph
#         test_edges = self.test_graph.adjacency_matrix().to_dense().view(-1)
#         test_true_edge_idx = torch.nonzero(test_edges).reshape(1, -1).squeeze(dim=0)
#         # initial positive and negative samples
#         positive_size = test_true_edge_idx.shape[0]
#         negative_size = ratio * positive_size
#         # reindex the index of false edges
#         neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
#         shuffle(neg_sample_idx)
#         neg_sample_idx = torch.tensor(neg_sample_idx[0: negative_size], dtype=torch.int64)
#         # re-obtain label combined true and false edge.
#         test_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
#         test_false_edge = torch.gather(all_edges, index=test_false_edge_idx, dim=0)
#         test_true_edge = torch.gather(test_edges, index=test_true_edge_idx, dim=0)
#         label = torch.cat([test_true_edge, test_false_edge], dim=0)
#
#         return test_true_edge_idx, test_false_edge_idx, label
#
#     # def generate_validation_data(self):
#     #     # obtain the index of false edges
#     #     all_edges = self.g.adjacency_matrix().to_dense().view(-1)
#     #     all_false_edge_idx = torch.nonzero(all_edges == 0).reshape(1, -1).squeeze(dim=0)
#     #
#     #     # obtain the index of true edges included in test graph
#     #     val_edges = self.train_graph.adjacency_matrix().to_dense().view(-1)
#     #     val_true_edge_idx = torch.nonzero(val_edges).reshape(1, -1).squeeze(dim=0)
#     #     # initial positive and negative samples
#     #     positive_size = val_edges.shape[0]
#     #     negative_size = positive_size
#     #
#     #     #reindex the index of true edges
#     #     pos_sample_idx = np.arange(0, val_true_edge_idx.shape[0], 1)
#     #     shuffle(pos_sample_idx)
#     #     pos_sample_idx = torch.tensor(pos_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
#     #
#     #     # reindex the index of false edges
#     #     neg_sample_idx = np.arange(0, all_false_edge_idx.shape[0], 1)
#     #     shuffle(neg_sample_idx)
#     #     neg_sample_idx = torch.tensor(neg_sample_idx[0: np.floor(int(0.2 * negative_size))], dtype=torch.int64)
#     #
#     #     # re-obtain label combined true and false edge.
#     #     val_pos_edge_idx = torch.gather(val_true_edge_idx, index=pos_sample_idx, dim=0)
#     #     val_true_edge = torch.gather(val_edges, index=val_pos_edge_idx, dim=0)
#     #     val_false_edge_idx = torch.gather(all_false_edge_idx, index=neg_sample_idx, dim=0)
#     #     val_false_edge = torch.gather(all_edges, index=val_false_edge_idx, dim=0)
#     #     label = torch.cat([val_true_edge, val_false_edge], dim=0)
#     #
#     #     return val_true_edge_idx, val_false_edge_idx, label
def precompute_dist_data(edge_index, num_nodes, approximate=0):
    '''
            Here dist is 1/real_dist, higher actually means closer, 0 means disconnected
            :return:
            '''
    graph = nx.Graph()
    edge_list = edge_index.transpose(1, 0).tolist()
    graph.add_edges_from(edge_list)

    n = num_nodes
    dists_array = np.zeros((n, n))
    # dists_dict = nx.all_pairs_shortest_path_length(graph,cutoff=approximate if approximate>0 else None)
    # dists_dict = {c[0]: c[1] for c in dists_dict}
    dists_dict = all_pairs_shortest_path_length_parallel(graph, cutoff=approximate if approximate > 0 else None)
    for i, node_i in enumerate(graph.nodes()):
        shortest_dist = dists_dict[node_i]
        for j, node_j in enumerate(graph.nodes()):
            dist = shortest_dist.get(node_j, -1)
            if dist != -1:
                # dists_array[i, j] = 1 / (dist + 1)
                dists_array[node_i, node_j] = 1 / (dist + 1)
    return dists_array


def all_pairs_shortest_path_length_parallel(graph,cutoff=None,num_workers=4):
    nodes = list(graph.nodes)
    random.shuffle(nodes)
    if len(nodes)<50:
        num_workers = int(num_workers/4)
    elif len(nodes)<400:
        num_workers = int(num_workers/2)

    pool = mp.Pool(processes=num_workers)
    results = [pool.apply_async(single_source_shortest_path_length_range,
            args=(graph, nodes[int(len(nodes)/num_workers*i):int(len(nodes)/num_workers*(i+1))], cutoff)) for i in range(num_workers)]
    output = [p.get() for p in results]
    dists_dict = merge_dicts(output)
    pool.close()
    pool.join()
    return dists_dict


def single_source_shortest_path_length_range(graph, node_range, cutoff):
    dists_dict = {}
    for node in node_range:
        dists_dict[node] = nx.single_source_shortest_path_length(graph, node, cutoff)
    return dists_dict


def merge_dicts(dicts):
    result = {}
    for dictionary in dicts:
        result.update(dictionary)
    return result


def duplicate_edges(edges):
    return np.concatenate((edges, edges[::-1,:]), axis=-1)


def preselect_anchor_1(data, layer_num=1, anchor_num=32, anchor_size_num=4, device='cpu', k=0.5):

    #graph = pyg_to_networkx(data)#新增
    graph = pyg_to_nx(data)
    betweenness_centrality = nx.betweenness_centrality(graph) #新增
    # 按介数中心性降序排序
    nodes = sorted(graph.nodes(), key=lambda x: betweenness_centrality[x], reverse=True) #新增
    data.anchor_size_num = anchor_size_num
    data.anchor_set = []
    anchor_num_per_size = anchor_num//anchor_size_num
    # 选择前k个节点随机被选成锚点
    selected_num = int(data.num_nodes*k)
    for i in range(anchor_size_num):
        selected_nodes = []
        anchor_size = 2**(i+1)-1
        selected_index = np.random.choice(selected_num, size=(layer_num,anchor_num_per_size,anchor_size), replace=True)
        selected_index = selected_index.flatten()
        for i in selected_index:
            selected_nodes.append(nodes[i])
        anchors = np.array(selected_nodes).reshape((layer_num, anchor_num_per_size, anchor_size)) #新增
        data.anchor_set.append(anchors)
    data.anchor_set_indicator = np.zeros((layer_num, anchor_num, data.num_nodes), dtype=int)

   # anchorset_id = get_random_anchorset(data.num_nodes,c=1)

    anchorset_id = get_betweenness_anchorset(graph, c=1) #利用介质中心性来选取锚点
    data.dists_max, data.dists_argmax = get_dist_max(anchorset_id, data.dists, device)


def preselect_anchor(data, layer_num=1, anchor_num=32, anchor_size_num=4, device='cpu'):

    data.anchor_size_num = anchor_size_num
    data.anchor_set = []
    anchor_num_per_size = anchor_num//anchor_size_num
    for i in range(anchor_size_num):
        anchor_size = 2**(i+1)-1
        anchors = np.random.choice(data.num_nodes, size=(layer_num,anchor_num_per_size,anchor_size), replace=True)  #改为每个节点只能被选择一次
        data.anchor_set.append(anchors)
    data.anchor_set_indicator = np.zeros((layer_num, anchor_num, data.num_nodes), dtype=int)
    anchorset_id = get_random_anchorset(data.num_nodes,c=1)
    data.dists_max, data.dists_argmax = get_dist_max(anchorset_id, data.dists, device)



def pyg_to_networkx(data):
    G = nx.DiGraph()
    # 获取边并转换格式
    edge_index = data.edge_index
    edges = edge_index.t().tolist()
    # 添加边到图中
    G.add_edges_from(edges)
    return G


def pyg_to_nx(data):
    G = nx.DiGraph()

    # 添加节点
    for i in range(data.num_nodes):
        G.add_node(i)

    # 添加边
    edges = data.edge_index.t().tolist()
    G.add_edges_from(edges)

    return G


def get_random_anchorset(n,c=0.5):
    m = int(np.log2(n))
    copy = int(c*m)
    anchorset_id = []
    for i in range(m):
        anchor_size = int(n/np.exp2(i + 1))
        for j in range(copy):
            anchorset_id.append(np.random.choice(n,size=anchor_size,replace=False))
    return anchorset_id


#利用介质中心性来选择锚点

def get_betweenness_anchorset(G, c=0.5):
    betweenness = nx.betweenness_centrality(G)
    nodes = sorted(G.nodes(), key=lambda x: betweenness[x], reverse=True)
    n = G.number_of_nodes()
    m = int(np.log2(n))
    copy = int(c * m)
    anchorset_id = []

    for i in range(m):
        anchor_size = int(n / np.exp2(i + 1))
        for j in range(copy):
            # 选择高介数中心性的节点作为锚点
            selected_anchors = nodes[:anchor_size]
            anchorset_id.append(selected_anchors)

    return anchorset_id

def get_dist_max(anchorset_id, dist, device):
    dist_max = torch.zeros((dist.shape[0],len(anchorset_id))).to(device)
    dist_argmax = torch.zeros((dist.shape[0],len(anchorset_id))).long().to(device)
    for i in range(len(anchorset_id)):
        temp_id = torch.as_tensor(anchorset_id[i], dtype=torch.long)
        dist_temp = dist[:, temp_id]
        dist_max_temp, dist_argmax_temp = torch.max(dist_temp, dim=-1)
        dist_max[:,i] = dist_max_temp
        dist_argmax[:,i] = temp_id[dist_argmax_temp]
    return dist_max, dist_argmax