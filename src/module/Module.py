from typing import Any

import torch
import torch.nn.functional as func
import pytorch_lightning as pl
import copy
import math
import numpy as np

from dgl.nn.pytorch.conv import SAGEConv
from pytorch_lightning.utilities.types import STEP_OUTPUT
from torch import nn
from src.utils.Functional import self_conv, compute_loss_para, info_nec_loss
from torch import optim
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision
from src.utils.Config import CONFIG
from torch.nn import init
import networkx as nx
from utils import compute_network_centrality_features

# 尝试导入torchdiffeq，如果没有则使用简单的Euler方法
try:
    from torchdiffeq import odeint

    HAS_TORCHDIFFEQ = True
except ImportError:
    HAS_TORCHDIFFEQ = False
    print("警告: torchdiffeq未安装，将使用简单的Euler方法求解ODE")


def get_edge_adjacency(g):
    N = g.number_of_nodes()
    edge_index = g.edges()
    adj = torch.zeros(N, N, dtype=torch.float32)
    adj[edge_index[0], edge_index[1]] = 1.0
    adj[edge_index[1], edge_index[0]] = 1.0  # 若为无向图
    return adj


def get_triangle_adjacency(g):
    N = g.number_of_nodes()
    # 转换为简单图（去除重边）
    nx_g = nx.Graph(g.to_networkx().to_undirected())  # 关键修改：用 Graph() 替换 MultiGraph

    adj = torch.zeros(N, N, dtype=torch.float32)

    # 获取所有三角形（三元环）
    triangles = [c for c in nx.cycle_basis(nx_g) if len(c) == 3]  # 现在可正常执行

    for tri in triangles:
        for i in range(3):
            for j in range(3):
                if i != j:
                    adj[tri[i], tri[j]] = 1.0
    return adj


def build_motif_adjs(g):
    motif_adjs = {
        'edge': get_edge_adjacency(g),
        'triangle': get_triangle_adjacency(g)
    }
    return motif_adjs


def ensure_tensor_device(tensor, target_device):
    """确保张量在目标设备上"""
    if tensor.device != target_device:
        return tensor.to(target_device)
    return tensor


def ensure_graph_device(graph, target_device):
    """确保图及其所有数据在目标设备上"""
    # 强制转换到目标设备
    graph = graph.to(target_device)
    # 确保图的节点特征也在正确设备上
    if 'feature' in graph.ndata:
        graph.ndata['feature'] = graph.ndata['feature'].to(target_device)

    return graph


# Nonlinear应先定义
class Nonlinear(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Nonlinear, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.act = nn.ReLU()
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.linear1(x)
        x = self.act(x)
        x = self.linear2(x)
        return x


class PGNN_layer(nn.Module):
    def __init__(self, input_dim, output_dim, dist_trainable=True):
        super(PGNN_layer, self).__init__()
        self.input_dim = input_dim
        self.dist_trainable = dist_trainable

        if self.dist_trainable:
            self.dist_compute = Nonlinear(1, output_dim, 1)

        self.linear_hidden = nn.Linear(input_dim * 2, output_dim)
        self.linear_out_position = nn.Linear(output_dim, 1)
        self.act = nn.ReLU()

        for m in self.modules():
            if isinstance(m, nn.Linear):
                # m.weight.data = init.xavier_uniform_(m.weight.data, gain=nn.init.calculate_gain('relu'))
                init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    # m.bias.data = init.constant_(m.bias.data, 0.0)
                    init.constant_(m.bias, 0.0)

    def forward(self, feature, dists_max, dists_argmax):
        # 确保所有输入在同一个设备上
        device = feature.device
        dists_max = dists_max.to(device)
        dists_argmax = dists_argmax.to(device)
        if self.dist_trainable:
            dists_max = self.dist_compute(dists_max.unsqueeze(-1)).squeeze()

        subset_features = feature[dists_argmax.flatten(), :]
        subset_features = subset_features.reshape((dists_argmax.shape[0], dists_argmax.shape[1],
                                                   feature.shape[1]))
        messages = subset_features * dists_max.unsqueeze(-1)

        # 确保连接后的维度与linear_hidden层的期望输入匹配
        self_feature = feature.unsqueeze(1).repeat(1, dists_max.shape[0], 1)
        messages = torch.cat((messages, self_feature), dim=-1)

        # 如果维度不匹配，调整messages的维度以匹配期望的input_dim*2
        expected_input_dim = self.input_dim * 2
        if messages.shape[-1] != expected_input_dim:
            if messages.shape[-1] > expected_input_dim:
                # 如果输入维度太大，截取前expected_input_dim个特征
                messages = messages[..., :expected_input_dim]
            else:
                # 如果输入维度太小，用零填充
                padding = torch.zeros(
                    messages.shape[:-1] + (expected_input_dim - messages.shape[-1],),
                    device=messages.device,
                    dtype=messages.dtype
                )
                messages = torch.cat([messages, padding], dim=-1)

        # 直接处理整个张量，避免批处理带来的尺寸问题
        # 使用更小的批处理大小来减少显存使用
        messages = self.linear_hidden(messages)

        # 分批处理激活函数以减少显存使用
        if messages.dim() > 2:
            # 如果是3维张量，分批处理激活函数
            original_shape = messages.shape
            messages = messages.view(-1, original_shape[-1])

            # 分批处理以减少显存使用
            batch_size = 5  # 极小的批处理大小以节省显存
            processed_batches = []  # 用于存储处理后的批次

            for i in range(0, messages.shape[0], batch_size):
                batch = messages[i:i + batch_size]
                # 使用torch.no_grad来减少显存使用
                with torch.no_grad():
                    batch_act = self.act(batch)
                # 立即将处理完的批次转移到CPU以释放GPU显存
                processed_batches.append(batch_act.cpu())
                # 删除临时变量以释放GPU显存
                del batch, batch_act

                # 强制垃圾回收以释放显存
                if i % 20 == 0:  # 每处理20个批次后清理一次
                    torch.cuda.empty_cache()

            # 在CPU上合并结果，然后移回GPU
            messages = torch.cat(processed_batches, dim=0).to(messages.device)
            # 清理临时变量
            del processed_batches
            # 再次清理显存
            torch.cuda.empty_cache()
            messages = messages.view(original_shape)
        else:
            messages = self.act(messages)

        out_position = self.linear_out_position(messages).squeeze(-1)  # n*m_out
        out_structure = torch.mean(messages, dim=1)  # n*d

        return out_position, out_structure


# class AnchorSetSampler:
#     """锚点集采样器"""
#
#     def __init__(self, num_anchors=10, sampling_method='random'):
#         self.num_anchors = num_anchors
#         self.sampling_method = sampling_method
#
#     def sample_anchors(self, num_nodes, device):
#         """采样锚点集"""
#         # 确保device是有效的
#         if device is None:
#             device = torch.device('cpu')
#         if self.sampling_method == 'random':
#             # 随机采样
#             anchor_indices = torch.randperm(num_nodes, device=device)[:self.num_anchors]
#         elif self.sampling_method == 'degree':
#             # 基于度数的采样（需要传入度数信息）
#             # 这里简化处理，实际使用时可以根据图的度数信息进行采样
#             anchor_indices = torch.randperm(num_nodes, device=device)[:self.num_anchors]
#         else:
#             anchor_indices = torch.randperm(num_nodes, device=device)[:self.num_anchors]
#
#         return anchor_indices
# class AnchorSetSampler:
#     """锚点集采样器"""
#
#     def __init__(self, num_anchors=10, sampling_method='betweenness'):
#         self.num_anchors = num_anchors
#         self.sampling_method = sampling_method
#         self.betweenness_cache = {}  # 缓存介数中心性结果
#
#     def sample_anchors(self, num_nodes, device, graph=None):
#         """采样锚点集"""
#         # 确保device是有效的
#         if device is None:
#             device = torch.device('cpu')
#         if self.sampling_method == 'random':
#             # 随机采样
#             anchor_indices = torch.randperm(num_nodes, device=device)[:self.num_anchors]
#         elif self.sampling_method == 'betweenness':
#             # 基于介数中心性采样
#             anchor_indices = self._sample_by_betweenness(graph, num_nodes, device)
#         elif self.sampling_method == 'degree':
#             # 基于度数的采样
#             anchor_indices = self._sample_by_degree(graph, num_nodes, device)
#         else:
#             anchor_indices = torch.randperm(num_nodes, device=device)[:self.num_anchors]
#
#         return anchor_indices
#
#     def _sample_by_betweenness(self, graph, num_nodes, device):
#         """基于介数中心性采样锚点"""
#         if graph is None:
#             return torch.randperm(num_nodes, device=device)[:self.num_anchors]
#
#         try:
#             # 计算介数中心性
#             betweenness = self._compute_betweenness_centrality(graph)
#
#             # 选择介数中心性最高的节点作为锚点
#             _, top_indices = torch.topk(betweenness, min(self.num_anchors, num_nodes))
#
#             return top_indices.to(device)
#
#         except Exception as e:
#             print(f"介数中心性计算失败，回退到随机采样: {e}")
#             return torch.randperm(num_nodes, device=device)[:self.num_anchors]
#
#     def _compute_betweenness_centrality(self, graph):
#         """计算介数中心性（带缓存）"""
#         import networkx as nx
#
#         # 使用图的边信息作为缓存键
#         edges = graph.edges()
#         graph_key = hash(str((edges[0].cpu().numpy().tobytes(), edges[1].cpu().numpy().tobytes())))
#
#         if graph_key in self.betweenness_cache:
#             return self.betweenness_cache[graph_key].to(graph.device)
#
#         # 将图移到CPU上进行计算
#         graph_cpu = graph.cpu()
#
#         # 将DGL图转换为NetworkX图
#         if hasattr(graph_cpu, 'to_networkx'):
#             nx_graph = graph_cpu.to_networkx()
#         else:
#             # 手动转换
#             edges_cpu = graph_cpu.edges()
#             nx_graph = nx.Graph()
#             nx_graph.add_edges_from(zip(edges_cpu[0].numpy(), edges_cpu[1].numpy()))
#
#         # 计算介数中心性
#         betweenness = nx.betweenness_centrality(nx_graph)
#
#         # 转换为张量
#         betweenness_tensor = torch.zeros(graph.number_of_nodes())
#         for node, centrality in betweenness.items():
#             betweenness_tensor[node] = centrality
#
#         # 缓存结果
#         self.betweenness_cache[graph_key] = betweenness_tensor
#
#         # 返回结果到原设备
#         return betweenness_tensor.to(graph.device)
#
#     def _compute_betweenness_centrality_approx(self, graph, k=100):
#         """近似计算介数中心性（采样k个节点）"""
#         import networkx as nx
#
#         graph_cpu = graph.cpu()
#
#         if hasattr(graph_cpu, 'to_networkx'):
#             nx_graph = graph_cpu.to_networkx()
#         else:
#             edges_cpu = graph_cpu.edges()
#             nx_graph = nx.Graph()
#             nx_graph.add_edges_from(zip(edges_cpu[0].numpy(), edges_cpu[1].numpy()))
#
#         # 近似计算，只采样k个节点
#         betweenness = nx.betweenness_centrality(nx_graph, k=min(k, nx_graph.number_of_nodes()))
#
#         betweenness_tensor = torch.zeros(graph.number_of_nodes(), device=graph.device)
#         for node, centrality in betweenness.items():
#             betweenness_tensor[node] = centrality
#
#         return betweenness_tensor
#     def _sample_by_degree(self, graph, num_nodes, device):
#         """基于度数采样锚点"""
#         if graph is None:
#             return torch.randperm(num_nodes, device=device)[:self.num_anchors]
#
#         # 计算度数
#         degrees = graph.in_degrees() + graph.out_degrees()
#
#         # 选择度数最高的节点
#         _, top_indices = torch.topk(degrees.float(), min(self.num_anchors, num_nodes))
#
#         return top_indices.to(device)
class AnchorSetSampler:
    """锚点集采样器 - 支持多种采样策略"""

    def __init__(self, num_anchors=10, sampling_method='network_features',
                 feature_dim=6, use_trainable_embedding=True, use_attention=True):
        self.num_anchors = num_anchors
        self.sampling_method = sampling_method
        self.feature_dim = feature_dim
        self.use_trainable_embedding = use_trainable_embedding
        self.use_attention = use_attention

        # 可训练的顶点嵌入
        if self.use_trainable_embedding:
            self.vertex_embeddings = None  # 将在第一次使用时初始化
            self.embedding_dim = feature_dim

            # 注意力机制
            if self.use_attention:
                self.attention = nn.Sequential(
                    nn.Linear(feature_dim, feature_dim // 2),
                    nn.ReLU(),
                    nn.Linear(feature_dim // 2, 1)
                )

    def _init_vertex_embeddings(self, num_nodes, device, centrality_features):
        """初始化可训练的顶点嵌入"""
        if self.vertex_embeddings is None:
            # 使用网络中心性特征初始化嵌入
            self.vertex_embeddings = nn.Parameter(
                centrality_features.clone().detach().to(device),
                requires_grad=True
            )
            print(f"初始化可训练顶点嵌入: {self.vertex_embeddings.shape}")

    def _compute_network_features(self, graph):
        """计算网络中心性特征"""

        return compute_network_centrality_features(graph)

    def _apply_attention(self, features):
        """应用注意力机制"""
        if not self.use_attention:
            return features, None

        # 计算注意力权重
        self.attention.to('cuda')
        attention_weights = self.attention(features)  # [N, 1]
        attention_weights = torch.softmax(attention_weights, dim=0)  # [N, 1]

        # 加权特征
        weighted_features = features * attention_weights
        return weighted_features, attention_weights

    def sample_anchors(self, num_nodes, device, graph):
        """采样锚点集"""
        if self.sampling_method == 'network_features':
            return self._sample_by_network_features(num_nodes, device, graph)
        elif self.sampling_method == 'betweenness':
            return self._sample_by_betweenness(num_nodes, device, graph)
        elif self.sampling_method == 'degree':
            return self._sample_by_degree(num_nodes, device, graph)
        elif self.sampling_method == 'random':
            return self._sample_random(num_nodes, device)
        else:
            print(f"未知的采样方法: {self.sampling_method}，使用随机采样")
            return self._sample_random(num_nodes, device)

    def _sample_by_network_features(self, num_nodes, device, graph):
        """基于网络特征的锚点选择"""
        # 计算网络中心性特征
        centrality_features = self._compute_network_features(graph)
        centrality_features = centrality_features.to(device)

        # 初始化可训练嵌入（如果需要）
        if self.use_trainable_embedding:
            self._init_vertex_embeddings(num_nodes, device, centrality_features)

            # 使用可训练嵌入
            if self.use_attention:
                weighted_features, attention_weights = self._apply_attention(self.vertex_embeddings)
                # 计算每个顶点的综合重要性分数
                importance_scores = torch.sum(weighted_features, dim=1)  # [N]
            else:
                importance_scores = torch.sum(self.vertex_embeddings, dim=1)  # [N]
        else:
            # 直接使用计算的特征
            if self.use_attention:
                weighted_features, attention_weights = self._apply_attention(centrality_features)
                importance_scores = torch.sum(weighted_features, dim=1)  # [N]
            else:
                importance_scores = torch.sum(centrality_features, dim=1)  # [N]

        # 选择重要性分数最高的顶点作为锚点
        _, anchor_indices = torch.topk(importance_scores, self.num_anchors)

        print(f"基于网络特征选择锚点，重要性分数范围: [{importance_scores.min():.4f}, {importance_scores.max():.4f}]")
        print(f"选择的锚点索引: {anchor_indices.tolist()}")

        return anchor_indices

    def _sample_by_betweenness(self, num_nodes, device, graph):
        """基于介数中心性的锚点选择"""
        try:
            # 转换为NetworkX图
            nx_g = graph.cpu().to_networkx().to_undirected()

            # 计算介数中心性
            betweenness = nx.betweenness_centrality(nx_g)

            # 转换为张量
            betweenness_scores = torch.tensor([betweenness.get(i, 0.0) for i in range(num_nodes)], device=device)

            # 选择介数中心性最高的顶点
            _, anchor_indices = torch.topk(betweenness_scores, self.num_anchors)

            print(f"基于介数中心性选择锚点")
            return anchor_indices

        except Exception as e:
            print(f"介数中心性计算失败: {e}，回退到随机采样")
            return self._sample_random(num_nodes, device)

    def _sample_by_degree(self, num_nodes, device, graph):
        """基于度的锚点选择"""
        try:
            # 转换为NetworkX图
            nx_g = graph.cpu().to_networkx().to_undirected()

            # 计算度
            degrees = dict(nx_g.degree())

            # 转换为张量
            degree_scores = torch.tensor([degrees.get(i, 0.0) for i in range(num_nodes)], device=device)

            # 选择度最高的顶点
            _, anchor_indices = torch.topk(degree_scores, self.num_anchors)

            print(f"基于度选择锚点")
            return anchor_indices

        except Exception as e:
            print(f"度计算失败: {e}，回退到随机采样")
            return self._sample_random(num_nodes, device)

    def _sample_random(self, num_nodes, device):
        """随机采样锚点"""
        anchor_indices = torch.randperm(num_nodes, device=device)[:self.num_anchors]
        print(f"随机采样锚点")
        return anchor_indices


class DistanceCalculator:
    """距离计算器"""

    def __init__(self, max_distance=10):
        self.max_distance = max_distance

    def compute_distances(self, graph, anchor_indices):
        """计算所有节点到锚点集的距离"""
        num_nodes = graph.number_of_nodes()
        num_anchors = len(anchor_indices)
        device = graph.device

        # 使用DGL的shortest_path_length计算距离
        distances = torch.full((num_nodes, num_anchors), float('inf'),
                               device=device, dtype=torch.float32)

        # 对每个锚点计算最短路径
        for i, anchor in enumerate(anchor_indices):
            # 使用BFS计算到锚点的距离
            dist_to_anchor = self._bfs_distance(graph, anchor.item(), num_nodes, device)
            distances[:, i] = dist_to_anchor

        # 将无穷大距离设为最大距离
        distances = torch.clamp(distances, max=self.max_distance)

        return distances

    def _bfs_distance(self, graph, start_node, num_nodes, device):
        """使用BFS计算到起始节点的距离"""
        distances = torch.full((num_nodes,), float('inf'),
                               device=device, dtype=torch.float32)
        distances[start_node] = 0

        # 使用DGL的邻居采样进行BFS
        frontier = [start_node]
        visited = set([start_node])

        for dist in range(self.max_distance):
            if not frontier:
                break

            new_frontier = []
            for node in frontier:
                # 获取邻居节点
                neighbors = graph.successors(node)
                for neighbor in neighbors:
                    if neighbor.item() not in visited:
                        visited.add(neighbor.item())
                        distances[neighbor] = dist + 1
                        new_frontier.append(neighbor.item())

            frontier = new_frontier

        return distances


class GaussianTemporalKernel(nn.Module):
    """高斯时间核，用于时间局部性加权"""

    def __init__(self, sigma=0.1):
        """
        Args:
            sigma: 高斯核的标准差，控制时间窗口大小
        """
        super(GaussianTemporalKernel, self).__init__()
        self.sigma = nn.Parameter(torch.tensor(sigma, dtype=torch.float32))

    def forward(self, pseudotime_i, pseudotime_j):
        """
        计算时间核权重
        Args:
            pseudotime_i: 当前细胞的伪时间 [N] 或标量
            pseudotime_j: 邻居细胞的伪时间 [N, M] 或 [N]
        Returns:
            weights: 时间核权重
        """
        if pseudotime_j.dim() == 1:
            time_diff = (pseudotime_i.unsqueeze(-1) - pseudotime_j.unsqueeze(0)) ** 2
        else:
            time_diff = (pseudotime_i.unsqueeze(-1) - pseudotime_j) ** 2

        weights = torch.exp(-time_diff / (2 * self.sigma ** 2 + 1e-8))
        return weights


class TemporalPositionalEncoding(nn.Module):
    """伪时间位置编码（类似于Transformer的Position Encoding）"""

    def __init__(self, d_model, max_time=1.0):
        """
        Args:
            d_model: 编码维度
            max_time: 最大伪时间值（归一化后通常为1.0）
        """
        super(TemporalPositionalEncoding, self).__init__()
        self.d_model = d_model
        self.max_time = max_time

        # 创建位置编码矩阵
        pe = torch.zeros(1000, d_model)  # 预设1000个时间点
        position = torch.arange(0, 1000).unsqueeze(1).float()

        # 计算分母项，确保维度匹配
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                             -(math.log(10000.0) / d_model))

        # 对于奇数维度的d_model，需要特殊处理
        sin_input = position * div_term[:min(len(div_term), (d_model + 1) // 2)]
        cos_input = position * div_term[:min(len(div_term), d_model // 2)]

        pe[:, 0::2] = torch.zeros_like(pe[:, 0::2])  # 初始化偶数列
        pe[:, 1::2] = torch.zeros_like(pe[:, 1::2])  # 初始化奇数列

        # 填充偶数列 (0, 2, 4, ...)
        if sin_input.size(1) > 0:
            pe[:, 0::2][:, :sin_input.size(1)] = torch.sin(sin_input)
        # 填充奇数列 (1, 3, 5, ...)
        if cos_input.size(1) > 0:
            pe[:, 1::2][:, :cos_input.size(1)] = torch.cos(cos_input)
        self.register_buffer('pe', pe)

    def forward(self, pseudotime):
        """
        Args:
            pseudotime: 伪时间值 [N] (值在[0, 1]之间)
        Returns:
            pos_encoding: 位置编码 [N, d_model]
        """
        # 将伪时间映射到[0, 999]范围
        time_indices = (pseudotime * 999).long().clamp(0, 999)
        return self.pe[time_indices]


class NeuralODELayer(nn.Module):
    """神经常微分方程层，用于变分层的连续时间建模"""

    def __init__(self, input_dim, hidden_dim, method='euler'):
        """
        Args:
            input_dim: 输入维度
            hidden_dim: 隐藏维度
            method: ODE求解方法 ('euler' 或 'rk4' 或 'dopri5')
        """
        super(NeuralODELayer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.method = method

        # ODE函数网络 f(z(t), t, θ)
        self.ode_func = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # +1 for time
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim)
        )

        # 初始化权重
        for m in self.ode_func.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0.0)

    def ode_func_wrapper(self, t, z):
        """ODE函数包装器，用于torchdiffeq"""
        # 将时间t广播到所有样本
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(z.size(0))
        t = t.unsqueeze(-1)  # [N, 1]

        # 拼接时间和状态
        zt = torch.cat([z, t], dim=-1)  # [N, input_dim + 1]

        # 计算导数
        dzdt = self.ode_func(zt)
        return dzdt

    def euler_solve(self, z0, t_eval):
        """简单的Euler方法求解ODE"""
        z = z0
        z_trajectory = [z0]

        for i in range(len(t_eval) - 1):
            dt = t_eval[i + 1] - t_eval[i]
            dzdt = self.ode_func_wrapper(t_eval[i], z)
            z = z + dt * dzdt
            z_trajectory.append(z)

        return torch.stack(z_trajectory, dim=0)

    def forward(self, z0, pseudotime):
        """
        Args:
            z0: 初始状态 [N, input_dim]
            pseudotime: 伪时间值 [N]
        Returns:
            z_t: 在伪时间点的状态 [N, input_dim]
        """
        device = z0.device

        # 构建时间评估点
        if pseudotime.dim() == 0:
            t_eval = torch.tensor([0.0, pseudotime.item()], device=device)
        else:
            # 为每个样本创建从0到其伪时间的路径
            t_eval_list = []
            z_t_list = []

            for i in range(z0.size(0)):
                t_i = torch.tensor([0.0, pseudotime[i].item()], device=device)

                if HAS_TORCHDIFFEQ and self.method != 'euler':
                    # 使用torchdiffeq求解
                    z_i = odeint(self.ode_func_wrapper, z0[i:i + 1], t_i, method=self.method)[-1]
                else:
                    # 使用Euler方法
                    z_i = self.euler_solve(z0[i:i + 1], t_i)[-1]

                z_t_list.append(z_i)

            return torch.cat(z_t_list, dim=0)

        # 批量求解
        if HAS_TORCHDIFFEQ and self.method != 'euler':
            z_t = odeint(self.ode_func_wrapper, z0, t_eval, method=self.method)[-1]
        else:
            z_t = self.euler_solve(z0, t_eval)[-1]

        return z_t


class MotifGCNLayerWithAttention(nn.Module):
    def __init__(self, in_dim, out_dim, motif_types=['triangle', 'edge']):
        super().__init__()
        self.motif_types = motif_types
        self.linears = nn.ModuleDict({
            motif: nn.Linear(in_dim, out_dim) for motif in motif_types
        })
        self.attn_linear = nn.Linear(len(motif_types) * out_dim, len(motif_types))
        self.out_linear = nn.Linear(len(motif_types) * out_dim, out_dim)

    def forward(self, x, motif_adjs):
        motif_outputs = []
        for motif in self.motif_types:
            adj = motif_adjs[motif]  # [N, N]
            h = torch.matmul(adj, x) / (adj.sum(dim=1, keepdim=True) + 1e-6)
            h = self.linears[motif](h)
            motif_outputs.append(h)
        h_cat = torch.cat(motif_outputs, dim=-1)  # [N, out_dim * motif_num]
        attn_weights = torch.softmax(self.attn_linear(h_cat), dim=-1)  # [N, motif_num]
        h_weighted = torch.cat([
            motif_outputs[i] * attn_weights[:, i:i + 1] for i in range(len(self.motif_types))
        ], dim=-1)
        out = self.out_linear(h_weighted)  # [N, out_dim]
        return out, attn_weights


class LocalPathEncoder(nn.Module):
    """局部路径编码器 - MotifGCN with Attention + 时间局部性"""

    def __init__(self, input_dim, hidden_dim=128, num_layers=3, motif_types=['triangle', 'edge'],
                 use_temporal_kernel=True, temporal_sigma=0.1):
        super(LocalPathEncoder, self).__init__()
        self.num_layers = num_layers
        self.use_temporal_kernel = use_temporal_kernel

        self.motif_types = motif_types
        self.layers = nn.ModuleList([
            MotifGCNLayerWithAttention(
                input_dim if i == 0 else hidden_dim, hidden_dim, motif_types=motif_types
            ) for i in range(num_layers)
        ])
        self.output_layer = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

        # 时间核（如果使用）
        if self.use_temporal_kernel:
            self.temporal_kernel = GaussianTemporalKernel(sigma=temporal_sigma)

    def forward(self, features, motif_adjs, pseudotime=None):
        # features: [N, input_dim]
        # motif_adjs: dict, 每种motif类型一个[N, N]邻接矩阵
        # pseudotime: [N] 伪时间值（可选）
        h = features

        # 注意：时间信息现在已通过时间特征编码在features中
        # 如果将来需要时间核加权，可以从features中提取时间特征进行加权
        if self.use_temporal_kernel and pseudotime is not None:
            # 时间信息已在features中，这里暂时不使用pseudotime参数
            # 如果将来需要，可以从features的后半部分提取时间特征
            pass  # 时间加权在消息传递层实现

        attn_list = []
        for layer in self.layers:
            h, attn = layer(h, motif_adjs)
            h = func.relu(h)
            attn_list.append(attn)
        h = self.output_layer(h)
        h = self.norm(h)
        return h, attn_list


# class LocalPathEncoder(nn.Module):
#     """局部路径编码器 - GraphSAGE"""
#
#     def __init__(self, input_dim, hidden_dim=128, num_layers=3):
#         super(LocalPathEncoder, self).__init__()
#         self.num_layers = num_layers
#
#         # 3层GraphSAGE
#         self.sage_layers = nn.ModuleList()
#         for i in range(num_layers):
#             if i == 0:
#                 self.sage_layers.append(SAGEConv(input_dim, hidden_dim, activation=torch.relu, aggregator_type='mean'))
#             else:
#                 self.sage_layers.append(SAGEConv(hidden_dim, hidden_dim, activation=torch.relu, aggregator_type='mean'))
#
#         # 输出层
#         self.output_layer = nn.Linear(hidden_dim, hidden_dim)
#         self.norm = nn.LayerNorm(hidden_dim)
#
#     def forward(self, graph, features):
#         # 确保特征在正确的设备上
#         device = graph.device
#         features = features.to(device)
#         h = features
#         for sage_layer in self.sage_layers:
#             h = sage_layer(graph, h)
#
#         h = self.output_layer(h)
#         h = self.norm(h)
#         return h


# class GlobalPathEncoder(nn.Module):
#     """全局路径编码器 - PGNN锚点机制"""
#
#     def __init__(self, input_dim, hidden_dim=128, num_anchors=10):
#         super(GlobalPathEncoder, self).__init__()
#         self.num_anchors = num_anchors
#         self.hidden_dim = hidden_dim
#
#         # PGNN层
#         self.pgnn_layer = PGNN_layer(input_dim, hidden_dim, dist_trainable=True)
#
#         # 锚点集采样器
#         self.anchor_sampler = AnchorSetSampler(num_anchors=num_anchors)
#
#         # 距离计算器
#         self.distance_calculator = DistanceCalculator()
#
#         # 位置嵌入层
#         self.position_embedding = nn.Linear(num_anchors, hidden_dim)
#
#         # 输出层
#         self.output_layer = nn.Linear(hidden_dim, hidden_dim)
#         self.norm = nn.LayerNorm(hidden_dim)
#
#     def forward(self, graph, features): # 910 200
#         num_nodes = graph.number_of_nodes()
#         device = graph.device
#         # 确保device是有效的
#         if device is None:
#             device = torch.device('cpu')
#
#         # 确保特征在正确的设备上
#         features = features.to(device)
#
#         # 采样锚点集
#         anchor_indices = self.anchor_sampler.sample_anchors(num_nodes, device)
#
#         # 计算距离
#         distances = self.distance_calculator.compute_distances(graph, anchor_indices)
#
#         # 归一化距离
#         distances_norm = distances / (distances.max() + 1e-8)
#
#         # 找到每个节点到锚点的最大距离和对应锚点
#         dists_max, dists_argmax = torch.max(distances_norm, dim=1)
#         # 确保所有张量在同一设备上
#         dists_max = dists_max.to(device)
#         dists_argmax = dists_argmax.to(device)
#
#         # PGNN处理
#         _, global_features = self.pgnn_layer(features, dists_max, dists_argmax.unsqueeze(1))
#
#         # 位置嵌入
#         position_emb = self.position_embedding(distances_norm)
#
#         # 融合全局特征和位置嵌入
#         global_features = global_features + position_emb
#
#         # 输出层
#         global_features = self.output_layer(global_features)
#         global_features = self.norm(global_features)
#
#         return global_features


class GlobalPathEncoder(nn.Module):
    """全局路径编码器 - PGNN锚点机制 + 时间感知"""

    def __init__(self, input_dim, hidden_dim=128, num_anchors=10, use_temporal_encoding=True):
        super(GlobalPathEncoder, self).__init__()
        self.input_dim = input_dim
        self.num_anchors = num_anchors
        self.hidden_dim = hidden_dim
        self.use_temporal_encoding = use_temporal_encoding

        # PGNN层
        self.pgnn_layer = PGNN_layer(input_dim, hidden_dim, dist_trainable=True)

        # 锚点采样器 - 使用网络特征方法
        self.anchor_sampler = AnchorSetSampler(
            num_anchors=num_anchors,
            sampling_method='network_features',
            feature_dim=6,
            use_trainable_embedding=True,
            use_attention=True
        )
        # 距离计算器
        self.distance_calculator = DistanceCalculator(max_distance=10)

        # 位置嵌入层
        self.position_embedding = nn.Linear(num_anchors, hidden_dim)

        # 伪时间位置编码
        if self.use_temporal_encoding:
            self.temporal_pos_encoding = TemporalPositionalEncoding(hidden_dim)
            # 用于融合时间位置编码的线性层
            self.temporal_fusion = nn.Linear(hidden_dim * 2, hidden_dim)

        # 输出层
        self.output_layer = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, graph, features, pseudotime=None):  # 910 200
        num_nodes = graph.number_of_nodes()
        device = graph.device
        # 确保device是有效的
        if device is None:
            device = torch.device('cpu')

        # 确保特征在正确的设备上
        features = features.to(device)

        # 时间敏感的锚点选择（现在从features中提取时间信息）
        # 由于时间特征已经拼接在features中，我们可以直接使用features进行时间感知的锚点选择
        # 检查features维度是否足够大（可能包含时间特征）
        if features.shape[1] > 100:  # 如果特征维度较大，可能包含时间特征
            try:
                anchor_indices = self._sample_temporal_aware_anchors(
                    num_nodes, device, graph, features
                )
            except Exception as e:
                print(f"时间感知锚点选择失败，回退到标准方法: {e}")
                anchor_indices = self.anchor_sampler.sample_anchors(num_nodes, device, graph)
        else:
            # 基于网络特征采样锚点集
            anchor_indices = self.anchor_sampler.sample_anchors(num_nodes, device, graph)

        # 计算距离
        distances = self.distance_calculator.compute_distances(graph, anchor_indices)

        # 归一化距离
        distances_norm = distances / (distances.max() + 1e-8)

        # 如果features包含时间特征，可以基于时间特征计算发育距离
        # 从features中提取时间相关特征（假设时间特征在features的后半部分）
        # 这里简化处理：使用features的相似度作为时间相似度的代理
        if features.shape[1] > 100:  # 如果特征维度较大，可能包含时间特征
            try:
                # 计算基于特征的相似度矩阵（可以作为时间相似度的代理）
                # 使用余弦相似度
                features_norm = torch.nn.functional.normalize(features, p=2, dim=1)
                feature_sim = torch.matmul(features_norm, features_norm.t())  # [N, N]
                # 将相似度转换为距离（1 - similarity）
                feature_dist = 1.0 - feature_sim

                # 对锚点的特征距离
                anchor_features = features[anchor_indices]  # [num_anchors, feat_dim]
                anchor_features_norm = torch.nn.functional.normalize(anchor_features, p=2, dim=1)
                feature_dist_to_anchors = 1.0 - torch.matmul(features_norm,
                                                             anchor_features_norm.t())  # [N, num_anchors]

                # 归一化特征距离
                if feature_dist_to_anchors.max() > 1e-8:
                    feature_dist_to_anchors = feature_dist_to_anchors / (feature_dist_to_anchors.max() + 1e-8)

                # 融合拓扑距离和特征距离（特征距离包含时间信息）
                distances_norm = 0.7 * distances_norm + 0.3 * feature_dist_to_anchors
            except Exception as e:
                # 如果计算失败，只使用拓扑距离
                pass

        # 找到每个节点到锚点的最大距离和对应锚点
        dists_max, dists_argmax = torch.max(distances_norm, dim=1)
        # 确保所有张量在同一设备上
        dists_max = dists_max.to(device)
        dists_argmax = dists_argmax.to(device)

        # PGNN处理
        _, global_features = self.pgnn_layer(features, dists_max, dists_argmax.unsqueeze(1))

        # 位置嵌入
        position_emb = self.position_embedding(distances_norm)

        # 如果使用时间编码，尝试从features中提取时间信息
        # 由于时间特征已经拼接在features中，我们可以使用features的某些维度作为时间位置编码
        if self.use_temporal_encoding:
            # 尝试从features中提取时间相关特征
            # 如果features维度足够大，可能包含时间特征（如峰值时间等）
            # 这里简化处理：使用features的一部分作为时间编码
            if features.shape[1] > 100:  # 如果特征维度较大，可能包含时间特征
                try:
                    # 使用features的后半部分（可能包含时间特征）进行时间位置编码
                    # 通过一个线性层将时间特征映射到hidden_dim
                    temporal_feat_dim = min(50, features.shape[1] // 4)  # 取features的后一部分作为时间特征
                    temporal_feat_slice = features[:, -temporal_feat_dim:]  # [N, temporal_feat_dim]
                    # 使用一个简单的线性变换将时间特征映射到hidden_dim
                    if not hasattr(self, 'temporal_feat_proj'):
                        self.temporal_feat_proj = nn.Linear(temporal_feat_dim, self.hidden_dim).to(device)
                    temporal_emb = self.temporal_feat_proj(temporal_feat_slice)  # [N, hidden_dim]
                    # 融合全局特征、位置嵌入和时间位置编码
                    combined_features = torch.cat([global_features + position_emb, temporal_emb], dim=-1)
                    global_features = self.temporal_fusion(combined_features)
                except Exception as e:
                    # 如果提取失败，只使用位置嵌入
                    print(f"时间特征提取失败，使用标准位置嵌入: {e}")
                    global_features = global_features + position_emb
            else:
                # 如果没有足够的时间特征，只使用位置嵌入
                global_features = global_features + position_emb
        else:
            # 融合全局特征和位置嵌入
            global_features = global_features + position_emb

        # 输出层
        global_features = self.output_layer(global_features)
        global_features = self.norm(global_features)

        return global_features

    def _sample_temporal_aware_anchors(self, num_nodes, device, graph, features):
        """
        时间敏感的锚点选择：优先选择在伪时间剧烈变化点具有高表达波动的基因
        现在从features中提取时间特征信息（时间特征已拼接在features中）
        """
        # 计算网络中心性特征
        centrality_features = self.anchor_sampler._compute_network_features(graph)
        centrality_features = centrality_features.to(device)

        # 从features中提取时间特征信息
        # 假设时间特征在features的后半部分（具体位置取决于时间特征维度）
        # 这里我们使用features的方差作为表达波动的代理
        expression_variance = features.std(dim=1).to(device)

        # 如果features包含时间梯度信息，可以提取（通常在时间特征的特定位置）
        # 简化处理：使用features的某些维度作为时间相关特征
        # 这里使用features的均值作为综合表达水平
        expression_mean = features.mean(dim=1).to(device)

        # 时间敏感得分 = 网络中心性 + α * 表达均值 + β * 表达波动
        # 表达均值高的基因通常在发育过程中起重要作用
        # 表达波动大的基因可能在时间变化点有重要作用
        alpha, beta = 0.3, 0.2
        temporal_score = centrality_features.sum(dim=1) + alpha * expression_mean + beta * expression_variance

        # 选择得分最高的节点作为锚点
        _, anchor_indices = torch.topk(temporal_score, self.num_anchors)

        return anchor_indices


class AttentionFusion(nn.Module):
    """注意力融合层"""

    def __init__(self, feature_dim=128):
        super(AttentionFusion, self).__init__()
        self.feature_dim = feature_dim

        # 注意力权重计算
        self.attention_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 2),  # 2个权重：局部和全局
            nn.Softmax(dim=-1)
        )

        # 融合后的特征变换
        self.fusion_layer = nn.Linear(feature_dim * 2, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, local_features, global_features):
        # 确保两个特征在同一设备上
        device = local_features.device
        global_features = global_features.to(device)
        # 计算注意力权重
        combined = torch.cat([local_features, global_features], dim=-1)
        attention_weights = self.attention_mlp(combined)  # [num_nodes, 2]

        # 加权融合
        weighted_local = local_features * attention_weights[:, 0:1]
        weighted_global = global_features * attention_weights[:, 1:2]

        # 拼接并变换
        fused_features = torch.cat([weighted_local, weighted_global], dim=-1)
        fused_features = self.fusion_layer(fused_features)
        fused_features = self.norm(fused_features)

        return fused_features, attention_weights


class DualPathEncoder(nn.Module):
    """双路径编码器"""

    def __init__(self, input_dim, hidden_dim=128, num_anchors=10):
        super(DualPathEncoder, self).__init__()

        # 局部路径
        self.local_encoder = LocalPathEncoder(input_dim, hidden_dim)

        # 全局路径
        self.global_encoder = GlobalPathEncoder(input_dim, hidden_dim, num_anchors)

        # 注意力融合
        self.attention_fusion = AttentionFusion(hidden_dim)

    # def forward(self, graph, features):#未加motif时的
    def forward(self, graph, features, motif_adjs=None, pseudotime=None):  # 加了motif和伪时间后的
        # 确保特征在正确的设备上
        device = graph.device
        if device is None:
            device = torch.device('cpu')
        features = features.to(device)
        # 注意：pseudotime参数现在主要用于兼容性，时间信息已编码在features中
        # 如果提供了pseudotime，需要检查类型（可能是numpy数组或torch tensor）
        if pseudotime is not None:
            if isinstance(pseudotime, np.ndarray):
                pseudotime = torch.from_numpy(pseudotime).to(device).to(torch.float32)
            elif isinstance(pseudotime, torch.Tensor):
                pseudotime = pseudotime.to(device)
        # 局部特征
        # local_features = self.local_encoder(graph, features)#未加motif时的
        if motif_adjs is None:
            raise ValueError('motif_adjs must be provided for LocalPathEncoder')
        local_features, _ = self.local_encoder(features, motif_adjs, pseudotime=pseudotime)  # 加了motif和伪时间后的

        # 全局特征
        global_features = self.global_encoder(graph, features, pseudotime=pseudotime)
        # 确保两个特征在同一设备上
        local_features = local_features.to(device)
        global_features = global_features.to(device)

        # 注意力融合
        fused_features, attention_weights = self.attention_fusion(local_features, global_features)

        return fused_features, attention_weights


class TemporalPositionWeightedInfoNCE:
    """时序位置加权的InfoNCE损失 - 支持时序对比对和时间距离权重"""

    def __init__(self, temperature=0.2, position_weight=0.5, temporal_weight=1.0, epsilon=0.01):
        """
        Args:
            temperature: 温度参数
            position_weight: 位置权重
            temporal_weight: 时间距离权重
            epsilon: 正样本对的伪时间间隔阈值
        """
        self.temperature = temperature
        self.position_weight = position_weight
        self.temporal_weight = temporal_weight
        self.epsilon = epsilon

    def __call__(self, query, pos_key, neg_keys, position_sim=None,
                 pseudotime_query=None, pseudotime_pos=None, pseudotime_neg=None):
        """
        时序加权InfoNCE损失
        Args:
            query: 查询特征 [d]
            pos_key: 正样本特征 [d]
            neg_keys: 负样本特征列表或张量 [k, d]
            position_sim: 位置相似性权重 [k] (可选)
            pseudotime_query: 查询的伪时间 (可选)
            pseudotime_pos: 正样本的伪时间 (可选)
            pseudotime_neg: 负样本的伪时间列表 (可选)
        """
        # 确保所有输入都是二维张量 (batch_size=1)
        query = query.unsqueeze(0)  # [1, d]
        pos_key = pos_key.unsqueeze(0)  # [1, d]

        # 计算正样本相似度
        pos_sim = torch.matmul(query, pos_key.t()) / self.temperature

        # 处理负样本
        if not isinstance(neg_keys, list):
            if neg_keys.dim() == 1:
                neg_keys = [neg_keys]
            else:
                neg_keys = list(neg_keys)

        if len(neg_keys) > 0:
            neg_keys = torch.stack(neg_keys, dim=0)  # [k, d]
            neg_sims = torch.matmul(query, neg_keys.t()) / self.temperature  # [1, k]

            # 计算时间距离权重（如果提供了伪时间）
            if pseudotime_query is not None and pseudotime_pos is not None and pseudotime_neg is not None:
                # 计算正样本对的时间距离
                pos_time_dist = (pseudotime_query - pseudotime_pos).abs()

                # 计算负样本对的时间距离
                if isinstance(pseudotime_neg, list):
                    neg_time_dists = torch.tensor([(pseudotime_query - pt).abs().item() for pt in pseudotime_neg],
                                                  device=query.device)
                else:
                    neg_time_dists = (pseudotime_query - pseudotime_neg).abs()

                # 计算时间距离权重：时间越接近，权重越小；时间越远，权重越大
                max_time_dist = max(1.0, neg_time_dists.max().item() if neg_time_dists.numel() > 0 else 1.0)
                temporal_weights = neg_time_dists / (max_time_dist + 1e-8)

                # 应用时间距离权重到负样本相似度
                neg_sims = neg_sims * (1 + self.temporal_weight * temporal_weights.unsqueeze(0))

            # 应用位置权重（如果提供）
            if position_sim is not None:
                if position_sim.dim() == 0:
                    position_sim = position_sim.unsqueeze(0)
                if position_sim.size(0) != neg_keys.size(0):
                    if position_sim.size(0) > neg_keys.size(0):
                        position_sim = position_sim[:neg_keys.size(0)]
                    else:
                        padding = torch.ones(neg_keys.size(0) - position_sim.size(0),
                                             device=position_sim.device)
                        position_sim = torch.cat([position_sim, padding], dim=0)
                neg_sims = neg_sims * (1 + self.position_weight * position_sim.unsqueeze(0))

            logits = torch.cat([pos_sim, neg_sims], dim=1)
        else:
            logits = pos_sim

        # 标签：正样本是第0个
        labels = torch.zeros(1, dtype=torch.long, device=query.device)

        # 计算交叉熵损失
        loss = torch.nn.functional.cross_entropy(logits, labels)

        return loss


class PositionWeightedInfoNCE:
    """位置加权的InfoNCE损失"""

    def __init__(self, temperature=0.2, position_weight=0.5):
        self.temperature = temperature
        self.position_weight = position_weight

    def __call__(self, query, pos_key, neg_keys, position_sim=None):
        """
        Args:
            query: 查询特征 [d]
            pos_key: 正样本特征 [d]
            neg_keys: 负样本特征列表 [k, d]
            position_sim: 位置相似性权重 [k]
        """
        # 确保所有输入都是二维张量 (batch_size=1)
        query = query.unsqueeze(0)  # [1, d]
        pos_key = pos_key.unsqueeze(0)  # [1, d]

        # 计算正样本相似度 [1, 1]
        pos_sim = torch.matmul(query, pos_key.t()) / self.temperature

        # 处理负样本
        if not isinstance(neg_keys, list):
            neg_keys = [neg_keys]

        # 堆叠负样本 [k, d]
        neg_keys = torch.stack(neg_keys, dim=0) if len(neg_keys) > 0 else torch.empty(0, query.size(1))
        k = neg_keys.size(0)  # 负样本数量

        # 计算负样本相似度 [1, k]
        if k > 0:
            neg_sims = torch.matmul(query, neg_keys.t()) / self.temperature  # [1, k]
        else:
            neg_sims = torch.empty(0, device=query.device)

        # 位置加权 - 只在有负样本时应用
        if position_sim is not None and k > 0:
            # 确保位置权重与负样本数量匹配
            if position_sim.dim() == 0:
                position_sim = position_sim.unsqueeze(0)

            # 修正维度匹配问题
            # 确保 position_sim 形状为 [k]
            if position_sim.size(0) != k:
                # 如果位置权重数量多于负样本，取前k个
                if position_sim.size(0) > k:
                    position_sim = position_sim[:k]
                # 如果位置权重数量少于负样本，填充为1.0
                else:
                    padding = torch.ones(k - position_sim.size(0), device=position_sim.device)
                    position_sim = torch.cat([position_sim, padding], dim=0)

            # 扩展位置权重以匹配负样本相似度形状
            position_weights = position_sim.view(1, -1)  # [1, k]
            neg_sims = neg_sims * (1 + self.position_weight * position_weights)

        # 构建logits [1, 1+k]
        if k > 0:
            logits = torch.cat([pos_sim, neg_sims], dim=1)  # [1, 1+k]
        else:
            logits = pos_sim  # 只有正样本

        # 标签：正样本是第0个
        labels = torch.zeros(1, dtype=torch.long, device=query.device)

        # 计算交叉熵损失
        loss = torch.nn.functional.cross_entropy(logits, labels)

        return loss


class BaseBlock(pl.LightningModule):
    def __init__(self, n_feat, layer_depth, dropout, activation):
        super(BaseBlock, self).__init__()

        if not isinstance(n_feat, int):
            raise Exception('n_feat must be an int')
        if not isinstance(layer_depth, int):
            raise Exception('layer_depth must be an int')
        if not isinstance(dropout, float):
            raise Exception('dropout must be a float')
        if not isinstance(activation, str):
            raise Exception('activation must be a str')

        if activation == 'elu':
            activation = nn.ELU()
        elif activation == 'relu':
            activation = nn.ReLU()

        self.module = nn.Sequential()
        for _ in range(layer_depth):
            self.module.append(
                nn.Sequential(
                    nn.LayerNorm(n_feat),
                    nn.Dropout(dropout),
                    nn.Linear(in_features=n_feat, out_features=n_feat),
                    activation
                )
            )

    def forward(self, x):
        out = x
        for m in self.module:
            out = m(out)

        return out


class TransLayer(pl.LightningModule):
    def __init__(self, n_feat, use_neural_ode=False, ode_method='euler'):
        super(TransLayer, self).__init__()
        if not isinstance(n_feat, int):
            raise Exception('n_gene must be an int')
        self.n_feat = n_feat
        self.use_neural_ode = use_neural_ode
        self.mean = SAGEConv(in_feats=n_feat, out_feats=n_feat, activation=lambda x: x, aggregator_type='mean')
        self.var = SAGEConv(in_feats=n_feat, out_feats=n_feat, activation=lambda x: x, aggregator_type='mean')

        # Neural ODE层（如果使用）
        if self.use_neural_ode:
            self.neural_ode = NeuralODELayer(n_feat, n_feat, method=ode_method)

    def forward(self, block, pseudotime=None):
        mean = self.mean(block, block.ndata['feature'])
        var = self.var(block, block.ndata['feature'])
        # gaussian_noise = torch.randn(mean.size(0), self.n_feat, device=CONFIG.DEVICE)
        gaussian_noise = torch.randn_like(mean)
        z0 = mean + gaussian_noise * torch.exp(var)

        # 如果使用Neural ODE且提供了伪时间，则通过ODE预测在该伪时间点的分布
        if self.use_neural_ode and pseudotime is not None:
            # 使用ODE求解器预测在特定伪时间点t下的潜变量分布
            z = self.neural_ode(z0, pseudotime)
        else:
            z = z0

        return mean, var, z


class EnhancedCVGAE(pl.LightningModule):
    """增强版CVGAE，使用双路径编码器"""

    def __init__(self, n_gene, n_feat, hidden_dim=128, num_anchors=10, use_neural_ode=False):
        super(EnhancedCVGAE, self).__init__()
        if not isinstance(n_gene, int):
            raise Exception('n_gene must be an int')
        if not isinstance(n_feat, int):
            raise Exception('n_feat must be an int')

        # 双路径编码器
        self.encoder = DualPathEncoder(n_feat, hidden_dim, num_anchors)

        # 变分层（支持Neural ODE）
        self.transformer = TransLayer(hidden_dim, use_neural_ode=use_neural_ode)

        # 解码器
        self.decoder = BaseBlock(
            n_feat=n_gene, layer_depth=4, dropout=0.2, activation='elu'
        )

        # 归一化层
        self.h_norm = nn.BatchNorm1d(hidden_dim)
        self.z_norm = nn.BatchNorm1d(hidden_dim)

    # def forward(self, block):#未加motif时的
    def forward(self, block, motif_adjs=None, pseudotime=None):  # 加了motif和伪时间后的
        # 确保图在正确的设备上
        device = self.device
        if device is None:
            device = torch.device('cpu')

        block = ensure_graph_device(block, device)
        # 注意：pseudotime参数现在主要用于兼容性，时间信息已编码在features中
        if pseudotime is not None:
            if isinstance(pseudotime, np.ndarray):
                pseudotime = torch.from_numpy(pseudotime).to(device).to(torch.float32)
            elif isinstance(pseudotime, torch.Tensor):
                pseudotime = pseudotime.to(device)

        # 双路径编码
        # h, attention_weights = self.encoder(block, block.ndata['feature'])#未加motif时的
        h, attention_weights = self.encoder(block, block.ndata['feature'], motif_adjs,
                                            pseudotime=pseudotime)  # 加了motif和伪时间后的
        h = self.h_norm(h)
        block.ndata['feature'] = h

        # 变分编码
        mean, var, z = self.transformer(block, pseudotime=pseudotime)
        z = self.z_norm(z)

        # 解码
        inferred_net = self_conv(z, z)
        inferred_net = self.decoder(inferred_net)

        return inferred_net, mean, var, z, attention_weights

    def momentum_update(self, param, momentum):
        self_param = self.state_dict()
        new_param = {}
        for k in self_param:
            if k in param:
                new_param[k] = momentum * self_param[k] + (1 - momentum) * param[k]
            else:
                new_param[k] = self_param[k]
        self.load_state_dict(new_param)


class EnhancedCLGVAE(pl.LightningModule):
    """增强版CLGVAE，使用双路径编码器和位置加权对比损失"""

    # def __init__(self, n_gene, n_feat, hidden_dim=128, num_anchors=10,device=None):#未加motif时的
    def __init__(self, n_gene, n_feat, hidden_dim=406, num_anchors=10, device=None, motif_adjs=None):  # 加了motif后的
        super(EnhancedCLGVAE, self).__init__()
        self.n_gene = n_gene
        self.n_feat = n_feat
        self.hidden_dim = hidden_dim
        # 强制使用GPU
        print("强制使用GPU\n")
        self.device1 = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("强制使用GPU2222\n")
        if device is not None:
            self.device1 = device
        self.motif_adjs = motif_adjs
        # 主编码器和动量编码器
        self.q_encoder = EnhancedCVGAE(n_gene, n_feat, n_feat, num_anchors)  # 将hidden_dim设为n_feat以解决维度不匹配
        self.k_encoder = copy.deepcopy(self.q_encoder)

        # 评估指标
        self.au_roc = BinaryAUROC()
        self.au_prc = BinaryAveragePrecision()

        # 负样本池
        self.neg_samples = []
        self.neg_samples_maxlen = 100

        # 位置加权InfoNCE损失（支持时序加权）
        self.position_weighted_info_nce = TemporalPositionWeightedInfoNCE(
            temperature=CONFIG.TEMPERATURE, position_weight=0.5, temporal_weight=1.0
        )
        # 存储伪时间数据（可选）
        self.pseudotime = None  # 保持为None，时间信息已编码在特征中

    # def forward(self, block):#未加了motif时的
    def forward(self, block, motif_adjs=None, pseudotime=None):  # 加了motif和伪时间后的
        # 确保图在正确的设备上
        device = self.device1
        if device is None:
            device = torch.device('cpu')
        block = ensure_graph_device(block, device)
        raw_block = ensure_graph_device(copy.deepcopy(block), device)
        # 注意：pseudotime参数现在主要用于兼容性，时间信息已编码在features中
        # 安全处理pseudotime参数以避免numpy数组访问.device属性
        if pseudotime is not None:
            if isinstance(pseudotime, np.ndarray):
                pseudotime = torch.from_numpy(pseudotime).to(device).to(torch.float32)
            elif isinstance(pseudotime, torch.Tensor):
                pseudotime = pseudotime.to(device)
        # 同样安全处理self.pseudotime，以防万一
        if hasattr(self, 'pseudotime') and self.pseudotime is not None:
            if isinstance(self.pseudotime, np.ndarray):
                self.pseudotime = torch.from_numpy(self.pseudotime).to(device).to(torch.float32)
            elif isinstance(self.pseudotime, torch.Tensor):
                self.pseudotime = self.pseudotime.to(device)

        # 主编码器
        # p_net, p_mean, p_var, p_h, p_attention = self.q_encoder(block)#未加了motif时的
        p_net, p_mean, p_var, p_h, p_attention = self.q_encoder(block, motif_adjs,
                                                                pseudotime=pseudotime)  # 加了motif和伪时间后的

        # 动量编码器
        # n_net, _, _, n_h, n_attention = self.k_encoder(raw_block)#未加了motif时的
        n_net, _, _, n_h, n_attention = self.k_encoder(raw_block, motif_adjs, pseudotime=pseudotime)  # 加了motif和伪时间后的

        return p_net, n_net, p_mean, p_var, p_h, n_h, p_attention, n_attention

    def compute_position_similarity(self, attention_weights):
        """计算位置相似性权重"""
        # 基于注意力权重的相似性
        # 这里简化处理，实际可以根据具体的生物学位置信息计算
        position_sim = torch.mean(attention_weights, dim=1)  # [num_nodes]
        return position_sim

    def training_step(self, batch, batch_idx):
        self.train()
        src_nodes, dst_nodes, batch = batch
        # 确保所有张量在正确的设备上
        device = self.device
        if device is None:
            device = torch.device('cpu')

        batch = ensure_graph_device(batch, device)

        # 获取特征
        query_readout = torch.sum(batch.ndata['feature'], dim=0)
        truth_net = batch.adjacency_matrix().to_dense().to(torch.int64)
        truth_net = ensure_tensor_device(truth_net, device)
        weight_tensor, norm = compute_loss_para(truth_net)

        # 前向传播
        # p_net, n_net, p_mean, p_var, p_h, n_h, p_attention, n_attention = self(batch,motif_adjs=truth_net)#未加motif时的
        # 前向传播 - 使用存储的motif_adjs和伪时间
        # 注意：由于时间特征已拼接在features中，pseudotime参数现在主要用于兼容性
        # 实际上模型不再需要原始的pseudotime数组，因为时间信息已编码在特征中
        pseudotime_batch = None
        # 安全地处理可能的pseudotime（防止numpy数组访问.device属性）
        if self.pseudotime is not None:
            if isinstance(self.pseudotime, np.ndarray):
                pseudotime_batch = torch.from_numpy(self.pseudotime).to(device).to(torch.float32)
            elif isinstance(self.pseudotime, torch.Tensor):
                pseudotime_batch = self.pseudotime.to(device)

        p_net, n_net, p_mean, p_var, p_h, n_h, p_attention, n_attention = self(batch, motif_adjs=self.motif_adjs,
                                                                               pseudotime=pseudotime_batch)  # 加了motif和伪时间后的
        # 重构损失 - 修正版本
        truth_net_float = truth_net.view(-1).to(torch.float64)
        p_bce_loss = norm * func.binary_cross_entropy_with_logits(
            p_net.view(-1), truth_net_float, weight=weight_tensor
        )
        n_bce_loss = norm * func.binary_cross_entropy_with_logits(
            n_net.view(-1), truth_net_float, weight=weight_tensor
        )

        # KL散度损失 - 修正版本
        # p_var = torch.clamp(p_var, min=-10.0, max=10.0)
        # 原始的KL散度公式: 0.5 * (1 + log(sigma^2) - mu^2 - sigma^2)
        # 其中 sigma^2 = exp(logvar) = exp(p_var)
        temp_calc = (1 + p_var - p_mean ** 2 - torch.exp(p_var)).sum(1).mean()
        kl_loss = -0.5 * temp_calc  # 负号是因为我们希望最大化ELBO
        # 删除临时变量以释放显存
        del temp_calc
        # kl_loss = 0.5 / p_net.size(0) * (1 + p_var - p_mean ** 2 - torch.exp(p_var)).sum(1).mean()
        # kl_loss = -0.5 * torch.sum(1 + p_var - p_mean.pow(2) - p_var.exp(), dim=1).mean()
        # kl_loss = -0.5 * torch.sum(1 + p_var - p_mean.pow(2) - p_var.exp(), dim=1).mean()
        # 位置加权对比损失
        pos_readout = torch.sum(p_h, dim=0).detach()
        n_readout = torch.sum(n_h, dim=0).detach()

        # 更新负样本池
        self.neg_samples.append(n_readout)
        if len(self.neg_samples) > self.neg_samples_maxlen:
            self.neg_samples.pop(0)

        # 计算位置相似性
        position_sim = self.compute_position_similarity(p_attention)

        # 位置加权InfoNCE损失（支持时序加权）
        # 注意：由于时间特征已编码在features中，这里不再需要原始的pseudotime数组
        # 时序对比对可以通过特征相似度来构建，而不是直接使用伪时间值
        pseudotime_query = None
        pseudotime_pos = None
        pseudotime_neg = None
        # 如果需要时序加权，可以从特征中提取时间信息，这里简化处理，暂时不使用

        # 使用更节省显存的方式计算info_nce_loss
        info_nce_loss = self.position_weighted_info_nce(
            query_readout.detach(), pos_readout.detach(), [x.detach() for x in self.neg_samples], position_sim.detach(),
            pseudotime_query=pseudotime_query, pseudotime_pos=pseudotime_pos, pseudotime_neg=pseudotime_neg
        )
        # info_nce_loss = 0

        # 总损失 - 修正版本，平衡各项损失
        # ELBO = E[log p(x|z)] - KL(q(z|x)||p(z))
        # 这里使用负ELBO作为损失，平衡各项损失权重
        loss = p_bce_loss + 0.01 * kl_loss + 0.1 * info_nce_loss + n_bce_loss
        # beta = min(1.0, float(self.current_epoch) / 10.0)
        # loss = (p_bce_loss - beta * 0.5 * kl_loss) - (0.1 * info_nce_loss - n_bce_loss)

        # 记录损失
        self.log('loss', loss, on_step=False, on_epoch=True)
        self.log('p_bce_loss', p_bce_loss, on_step=False, on_epoch=True)
        self.log('kl_loss', kl_loss, on_step=False, on_epoch=True)
        self.log('info_nce_loss', info_nce_loss, on_step=False, on_epoch=True)

        # 打印训练信息
        self.print(f'Loss: {loss:.4f}, P_BCE: {p_bce_loss:.4f}, KL: {kl_loss:.4f}, InfoNCE: {info_nce_loss:.4f}')

        # 计算评估指标 - 使用更节省显存的方式
        with torch.no_grad():
            training_step_au_roc = self.au_roc(p_net, truth_net)
            training_step_au_prc = self.au_prc(p_net, truth_net)
        self.print(f'AUROC: {training_step_au_roc:.4f}, AUPRC: {training_step_au_prc:.4f}')

        # 重置指标
        self.au_roc.reset()
        self.au_prc.reset()

        return loss

    def configure_optimizers(self):
        params_to_update = []
        for _, param in self.q_encoder.named_parameters():
            params_to_update.append(param)
        optimizer = optim.Adam(params_to_update, lr=CONFIG.LEARNING_RATE, weight_decay=CONFIG.WEIGHT_DECAY)
        return optimizer

    def backward(self, loss, **kwargs):
        loss.backward()
        # 更新动量编码器参数
        self.k_encoder.momentum_update(self.q_encoder.state_dict(), CONFIG.MOMENTUM)


class BaseEncoder(pl.LightningModule):
    def __init__(self, n_feat):
        super(BaseEncoder, self).__init__()

        if not isinstance(n_feat, int):
            raise Exception('n_feat must be an int')

        self.module = nn.Sequential(
            SAGEConv(in_feats=n_feat, out_feats=n_feat, activation=torch.relu, aggregator_type='mean'),
            SAGEConv(in_feats=n_feat, out_feats=n_feat, activation=torch.relu, aggregator_type='mean'),
            SAGEConv(in_feats=n_feat, out_feats=n_feat, activation=torch.relu, aggregator_type='mean')
        )

    def forward(self, block):
        out = block.ndata['feature']
        out = self.module[0](block, out)
        out = self.module[1](block, out)
        out = self.module[2](block, out)

        return out


# class TransLayer(pl.LightningModule):
#     def __init__(self, n_feat):
#         super(TransLayer, self).__init__()
#
#         if not isinstance(n_feat, int):
#             raise Exception('n_gene must be an int')
#
#         self.n_feat = n_feat
#         self.mean = SAGEConv(in_feats=n_feat, out_feats=n_feat, activation=lambda x: x, aggregator_type='mean')
#         self.var = SAGEConv(in_feats=n_feat, out_feats=n_feat, activation=lambda x: x, aggregator_type='mean')
#
#     def forward(self, block):
#         mean = self.mean(block, block.ndata['feature'])
#         var = self.var(block, block.ndata['feature'])
#
#         gaussian_noise = torch.randn(mean.size(0), self.n_feat, device=self.device)
#         z = mean + gaussian_noise * torch.exp(var)
#
#         return mean, var, z


class CVGAE(pl.LightningModule):
    def __init__(self, n_gene, n_feat):
        super(CVGAE, self).__init__()

        if not isinstance(n_gene, int):
            raise Exception('n_gene must be an int')
        if not isinstance(n_feat, int):
            raise Exception('n_feat must be an int')

        self.encoder = BaseEncoder(n_feat=n_feat)
        self.transformer = TransLayer(n_feat=n_feat)
        self.decoder = BaseBlock(
            n_feat=n_gene, layer_depth=4, dropout=0.2, activation='elu'
        )

        self.h_norm = nn.BatchNorm1d(n_feat)
        self.z_norm = nn.BatchNorm1d(n_feat)

    def forward(self, block):
        h = self.encoder(block)
        h = self.h_norm(h)
        block.ndata['feature'] = h

        mean, var, z = self.transformer(block)
        z = self.z_norm(z)
        inferred_net = self_conv(z, z)
        inferred_net = self.decoder(inferred_net)

        return inferred_net, mean, var, z

    '''def momentum_update(self, param, momentum):
        self_param = self.state_dict()
        new_param = {}
        for k in self_param:
            new_param[k] = momentum * self_param[k] + (1 - momentum) * param[k]
        self.load_state_dict(new_param)'''

    def momentum_update(self, param, momentum):
        self_param = self.state_dict()  # 获取当前模型的参数状态
        new_param = {}  # 初始化一个空字典来存储更新后的参数
        for k in self_param:
            if k in param:
                new_param[k] = momentum * self_param[k] + (1 - momentum) * param[k]
            else:
                new_param[k] = self_param[k]
        # return new_param
        self.load_state_dict(new_param)


class CLGVAE(pl.LightningModule):
    def __init__(self, n_gene, n_feat):
        super(CLGVAE, self).__init__()

        self.n_gene = n_gene
        self.n_feat = n_feat

        # init q_encoder and k_encoder with same initial weight
        self.q_encoder = CVGAE(n_gene, n_feat)
        self.k_encoder = copy.deepcopy(self.q_encoder)

        self.au_roc = BinaryAUROC()
        self.au_prc = BinaryAveragePrecision()

        self.neg_samples = []
        self.neg_samples_maxlen = 100  # 限制负样本池长度

    def forward(self, block):
        raw_block = copy.deepcopy(block)
        p_net, p_mean, p_var, p_h = self.q_encoder(block)
        n_net, _, _, n_h, = self.k_encoder(raw_block)

        return p_net, n_net, p_mean, p_var, p_h, n_h

    def training_step(self, batch, batch_idx):
        self.train()
        src_nodes, dst_nodes, batch = batch
        query_readout = torch.sum(batch.ndata['feature'], dim=0)
        truth_net = batch.adjacency_matrix().to_dense().to(torch.int64)
        truth_net = truth_net.to("cuda:0")
        weight_tensor, norm = compute_loss_para(truth_net)

        p_net, n_net, p_mean, p_var, p_h, n_h = self(batch)
        # truth_net must be cast to the torch.float64
        p_bce_loss = norm * func.binary_cross_entropy_with_logits(
            p_net.view(-1), truth_net.view(-1).to(torch.float64), weight=weight_tensor
        )
        kl_loss = 0.5 / p_net.size(0) * (1 + 2 * p_var - p_mean ** 2 - torch.exp(p_var) ** 2).sum(1).mean()
        n_bce_loss = norm * func.binary_cross_entropy_with_logits(
            n_net.view(-1), truth_net.view(-1).to(torch.float64), weight=weight_tensor
        )

        pos_readout = torch.sum(p_h, dim=0).detach()
        n_readout = torch.sum(n_h, dim=0).detach()
        self.neg_samples.append(n_readout)
        if len(self.neg_samples) > self.neg_samples_maxlen:
            self.neg_samples.pop(0)
        info_nce_loss = info_nec_loss(query_readout, pos_readout, self.neg_samples, temperature=CONFIG.TEMPERATURE)

        loss = (p_bce_loss - 0.5 * kl_loss) - (0.1 * info_nce_loss - n_bce_loss)
        # loss = (p_bce_loss - 0.5 * kl_loss)
        self.log('loss', loss, on_step=False, on_epoch=True)
        self.print(loss)
        self.print(
            'p_bce_loss:{},   kl_loss:{},   info_nce_loss:{}'.format(p_bce_loss, kl_loss, info_nce_loss)
        )

        training_step_au_roc = self.au_roc(p_net, truth_net)
        training_step_au_prc = self.au_prc(p_net, truth_net)
        self.print('auroc:{},auprc;{}'.format(training_step_au_roc, training_step_au_prc))
        self.au_roc.reset()
        self.au_prc.reset()

        return loss

    def configure_optimizers(self):
        params_to_update = []
        for _, param in self.q_encoder.named_parameters():
            params_to_update.append(param)
        optimizer = optim.Adam(params_to_update, lr=CONFIG.LEARNING_RATE, weight_decay=CONFIG.WEIGHT_DECAY)

        return optimizer

    def backward(self, loss, **kwargs):
        loss.backward()
        # update q_encoder weight manually
        self.k_encoder.momentum_update(self.q_encoder.state_dict(), CONFIG.MOMENTUM)
