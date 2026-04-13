import numpy.random
import torch
import random
import numpy as np
from numpy.random import shuffle

from .Config import CONFIG


def self_conv(signal, moment):
    signal = torch.fft.fft2(input=signal, norm='ortho')
    moment = torch.fft.fft2(input=moment, norm='ortho')

    out = torch.matmul(moment, signal.t())
    out = torch.fft.ifft2(input=out, norm='ortho').to(torch.float32)

    return out


def compute_loss_para(adj):
    pos_weight = ((adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum())
    norm = (adj.shape[0] * adj.shape[0] / float((adj.shape[0] * adj.shape[0] - adj.sum()) * 2))
    weight_mask = adj.view(-1) == 1
    weight_tensor = torch.ones(weight_mask.size(0)).to('cuda:0')

    weight_tensor[weight_mask] = pos_weight
    return weight_tensor, norm


def info_nec_loss(query, pos_key, neg_keys, temperature):
    tensor_sum = torch.tensor([0.], device=CONFIG.DEVICE, dtype=torch.float32)
    for tensor in neg_keys:
        tensor_sum += torch.exp(torch.matmul(query, tensor.t()) / temperature)

    return -(torch.log10_(torch.exp(torch.matmul(query, pos_key) / temperature)) - torch.log(tensor_sum))


def compute_epr_score(predictions, true_edges, false_edges, k=None):
    """
    计算EPR (Edge Prediction Ratio) 指标

    Args:
        predictions: 模型预测的邻接矩阵 [N, N]
        true_edges: 真实边的索引 [(i, j), ...]
        false_edges: 虚假边的索引 [(i, j), ...]
        k: 要评估的前K条边，如果为None则使用真实边数

    Returns:
        epr_score: EPR分数
        precision_at_k: 前K条边的精确率
        recall_at_k: 前K条边的召回率
    """
    if k is None:
        k = len(true_edges)

    # 获取所有边的预测分数
    all_edge_scores = []
    edge_labels = []

    # 真实边的分数和标签
    for i, j in true_edges:
        score = predictions[i, j].item()
        all_edge_scores.append(score)
        edge_labels.append(1)

    # 虚假边的分数和标签
    for i, j in false_edges:
        score = predictions[i, j].item()
        all_edge_scores.append(score)
        edge_labels.append(0)

    # 转换为numpy数组
    all_edge_scores = np.array(all_edge_scores)
    edge_labels = np.array(edge_labels)

    # 按预测分数降序排序
    sorted_indices = np.argsort(all_edge_scores)[::-1]
    sorted_labels = edge_labels[sorted_indices]

    # 计算前K条边的指标
    top_k_labels = sorted_labels[:k]

    # 计算真阳性、假阳性等
    tp = np.sum(top_k_labels == 1)
    fp = np.sum(top_k_labels == 0)
    fn = len(true_edges) - tp
    tn = len(false_edges) - fp

    # 计算EPR (真阳性比例)
    epr_score = tp / k if k > 0 else 0.0

    # 计算精确率和召回率
    precision_at_k = tp / k if k > 0 else 0.0
    recall_at_k = tp / len(true_edges) if len(true_edges) > 0 else 0.0

    return epr_score, precision_at_k, recall_at_k


def compute_epr_at_different_k(predictions, true_edges, false_edges, k_values=None):
    """
    计算不同K值下的EPR指标

    Args:
        predictions: 模型预测的邻接矩阵 [N, j], ...]
        false_edges: 虚假边的索引 [(i, j), ...]
        k_values: K值列表，如果为None则使用默认值

    Returns:
        results: 包含不同K值下EPR指标的字典
    """
    if k_values is None:
        # 默认K值：真实边数的不同比例
        total_true_edges = len(true_edges)
        k_values = [
            int(total_true_edges * 0.1),  # 10%
            int(total_true_edges * 0.2),  # 20%
            int(total_true_edges * 0.3),  # 30%
            int(total_true_edges * 0.4),  # 40%
            int(total_true_edges * 0.5),  # 50%
            int(total_true_edges * 0.6),  # 60%
            int(total_true_edges * 0.7),  # 70%
            int(total_true_edges * 0.8),  # 80%
            int(total_true_edges * 0.9),  # 90%
            total_true_edges  # 100%
        ]
        # 过滤掉0值
        k_values = [k for k in k_values if k > 0]

    results = {}
    for k in k_values:
        if k <= 0:
            continue
        epr_score, precision_at_k, recall_at_k = compute_epr_score(
            predictions, true_edges, false_edges, k
        )
        results[f'K={k}'] = {
            'EPR': epr_score,
            'Precision@K': precision_at_k,
            'Recall@K': recall_at_k
        }

    return results


def compute_network_centrality_features(g):
    """
    计算网络的多种中心性指标，为每个顶点构建网络特征

    Args:
        g: DGL图

    Returns:
        centrality_features: [N, 6] 张量，每行包含一个顶点的6个中心性指标
    """
    import networkx as nx

    # 转换为NetworkX图（无向图）
    nx_g = g.cpu().to_networkx().to_undirected()
    N = nx_g.number_of_nodes()

    # 计算各种中心性指标
    try:
        # 介数中心性
        betweenness = nx.betweenness_centrality(nx_g)
    except:
        print("警告：介数中心性计算失败，使用随机值")
        betweenness = {i: np.random.random() for i in range(N)}

    try:
        # 度中心性
        degree_cent = nx.degree_centrality(nx_g)
    except:
        print("警告：度中心性计算失败，使用随机值")
        degree_cent = {i: np.random.random() for i in range(N)}

    try:
        # 聚类系数
        clustering = nx.clustering(nx_g)
    except:
        print("警告：聚类系数计算失败，使用随机值")
        clustering = {i: np.random.random() for i in range(N)}

    try:
        # 接近中心性
        closeness = nx.closeness_centrality(nx_g)
    except:
        print("警告：接近中心性计算失败，使用随机值")
        closeness = {i: np.random.random() for i in range(N)}

    try:
        # 特征向量中心性
        eigenvector = nx.eigenvector_centrality(nx_g, max_iter=5000, tol=1e-9)
    except:
       try:
        print("警告：特征向量中心性计算失败，尝试使用PageRank")
        eigenvector = nx.pagerank(nx_g, max_iter=5000)
       except Exception as e:
           print("使用度中心性作为特征向量中心性的备份")
           # 最终回退到度中心性
           degree_cent = nx.degree_centrality(nx_g)
           eigenvector = degree_cent

    # 度（原始度数，不是归一化的）
    degrees = dict(nx_g.degree())

    # 构建特征矩阵 [N, 6]
    centrality_features = torch.zeros(N, 6)

    for i in range(N):
        centrality_features[i, 0] = betweenness.get(i, 0.0)  # 介数中心性
        centrality_features[i, 1] = degrees.get(i, 0.0)  # 度
        centrality_features[i, 2] = clustering.get(i, 0.0)  # 聚类系数
        centrality_features[i, 3] = degree_cent.get(i, 0.0)  # 度中心性
        centrality_features[i, 4] = closeness.get(i, 0.0)  # 接近中心性
        centrality_features[i, 5] = eigenvector.get(i, 0.0)  # 特征向量中心性

    # 归一化特征（可选）
    # centrality_features = (centrality_features - centrality_features.mean(dim=0)) / (centrality_features.std(dim=0) + 1e-8)

    return centrality_features


def compute_network_centrality_features_robust(g, max_iter=1000):
    """
    更鲁棒的网络中心性计算，包含错误处理和回退策略

    Args:
        g: DGL图
        max_iter: 特征向量中心性的最大迭代次数

    Returns:
        centrality_features: [N, 6] 张量，每行包含一个顶点的6个中心性指标
    """
    import networkx as nx

    # 转换为NetworkX图（无向图）
    nx_g = g.cpu().to_networkx().to_undirected()
    N = nx_g.number_of_nodes()

    # 初始化特征矩阵
    centrality_features = torch.zeros(N, 6)

    # 1. 介数中心性
    try:
        betweenness = nx.betweenness_centrality(nx_g)
        for i in range(N):
            centrality_features[i, 0] = betweenness.get(i, 0.0)
    except Exception as e:
        print(f"介数中心性计算失败: {e}，使用度中心性作为替代")
        try:
            degree_cent = nx.degree_centrality(nx_g)
            for i in range(N):
                centrality_features[i, 0] = degree_cent.get(i, 0.0)
        except:
            print("度中心性也失败，使用随机值")
            centrality_features[:, 0] = torch.rand(N)

    # 2. 度
    try:
        degrees = dict(nx_g.degree())
        for i in range(N):
            centrality_features[i, 1] = degrees.get(i, 0.0)
    except:
        print("度计算失败，使用随机值")
        centrality_features[:, 1] = torch.rand(N)

    # 3. 聚类系数
    try:
        clustering = nx.clustering(nx_g)
        for i in range(N):
            centrality_features[i, 2] = clustering.get(i, 0.0)
    except:
        print("聚类系数计算失败，使用随机值")
        centrality_features[:, 2] = torch.rand(N)

    # 4. 度中心性
    try:
        degree_cent = nx.degree_centrality(nx_g)
        for i in range(N):
            centrality_features[i, 3] = degree_cent.get(i, 0.0)
    except:
        print("度中心性计算失败，使用随机值")
        centrality_features[:, 3] = torch.rand(N)

    # 5. 接近中心性
    try:
        closeness = nx.closeness_centrality(nx_g)
        for i in range(N):
            centrality_features[i, 4] = closeness.get(i, 0.0)
    except:
        print("接近中心性计算失败，使用随机值")
        centrality_features[:, 4] = torch.rand(N)

    # 6. 特征向量中心性
    try:
        eigenvector = nx.eigenvector_centrality(nx_g, max_iter=max_iter)
        for i in range(N):
            centrality_features[i, 5] = eigenvector.get(i, 0.0)
    except Exception as e:
        print(f"特征向量中心性计算失败: {e}，使用度中心性作为替代")
        try:
            degree_cent = nx.degree_centrality(nx_g)
            for i in range(N):
                centrality_features[i, 5] = degree_cent.get(i, 0.0)
        except:
            print("度中心性也失败，使用随机值")
            centrality_features[:, 5] = torch.rand(N)

    return centrality_features
