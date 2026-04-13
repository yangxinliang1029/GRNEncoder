import json
import os
import time
import numpy as np
import torch
from pytorch_lightning import Trainer
from dgl.dataloading import DataLoader, ShaDowKHopSampler
from pytorch_lightning.callbacks import EarlyStopping
from utils.Data import Preprocessor_2
from module.Module import CLGVAE
from torchmetrics.classification import (
    BinaryAUROC, BinaryAveragePrecision, BinaryAccuracy, BinaryF1Score, BinaryPrecision,
    BinaryRecall, BinaryMatthewsCorrCoef
)
from utils.Config import CONFIG
from utils.DeepProfile import apply_deepprofile_reduction


def run_experiment_with_deepprofile(exp_path, tpy_path, sr, use_deepprofile=True,
                                    latent_dim=100, hidden_dims=[512, 256, 128],
                                    deepprofile_epochs=100):
    """运行单个实验"""

    print(f"开始实验 - DeepProfile: {use_deepprofile}")
    start_time = time.time()

    # 数据预处理
    if use_deepprofile:
        preprocessor = Preprocessor_2(
            exp_path, tpy_path, sr,
            use_deepprofile=True,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            deepprofile_epochs=deepprofile_epochs
        )
    else:
        preprocessor = Preprocessor_2(exp_path, tpy_path, sr)

    preprocessing_time = time.time() - start_time
    print(f"数据预处理完成，耗时: {preprocessing_time:.2f}秒")

    # 模型训练
    n_gene, n_feat = preprocessor.exp.shape
    model = CLGVAE(n_gene, n_feat)

    early_stop_callback = EarlyStopping(monitor='loss', patience=CONFIG.PATIENCE, mode='min')
    trainer = Trainer(
        accelerator='gpu', max_epochs=CONFIG.EPOCH, devices='auto', logger=False,
        fast_dev_run=False, enable_checkpointing=False, callbacks=[early_stop_callback]
    )

    sampler = ShaDowKHopSampler([150, 50, 10])
    dataloader = DataLoader(
        preprocessor.train_graph, preprocessor.train_graph.nodes(), sampler,
        batch_size=n_gene, shuffle=False, drop_last=False
    )

    training_start = time.time()
    trainer.fit(model, dataloader)
    training_time = time.time() - training_start
    print(f"模型训练完成，耗时: {training_time:.2f}秒")

    # 模型评估
    model.eval()
    g_net, _, _, _, _, _ = model(preprocessor.train_graph)
    preds = g_net.view(-1)

    # 评估指标
    roc = BinaryAUROC()
    prc = BinaryAveragePrecision()
    accuracy = BinaryAccuracy(threshold=0.5)
    f1 = BinaryF1Score(threshold=0.5)
    precision = BinaryPrecision(threshold=0.5)
    mcc = BinaryMatthewsCorrCoef(0.5)
    recall = BinaryRecall(threshold=0.5)

    results = {}

    for i, r in enumerate([1, 4, 9, 19]):
        roc_scores, prc_scores, acc_scores, f1_scores = [], [], [], []
        precision_scores, mcc_scores, recall_scores = [], [], []

        for _ in range(20):
            test_true_edge_idx, test_false_edge_idx, label = preprocessor.generate_test_data(r)
            tmp1 = torch.gather(preds, index=test_true_edge_idx, dim=0)
            tmp2 = torch.gather(preds, index=test_false_edge_idx, dim=0)
            pred = torch.cat([tmp1, tmp2], dim=0)

            roc_scores.append(roc(pred, label.to(torch.int64)).item())
            prc_scores.append(prc(pred, label.to(torch.int64)).item())
            acc_scores.append(accuracy(pred, label.to(torch.int64)).item())
            f1_scores.append(f1(pred, label.to(torch.int64)).item())
            recall_scores.append(recall(pred, label.to(torch.int64)).item())
            precision_scores.append(precision(pred, label.to(torch.int64)).item())
            mcc_scores.append(mcc(pred, label.to(torch.int64)).item())

        results[f'ratio_{r}'] = {
            'auroc': np.mean(roc_scores),
            'auprc': np.mean(prc_scores),
            'accuracy': np.mean(acc_scores),
            'f1': np.mean(f1_scores),
            'recall': np.mean(recall_scores),
            'precision': np.mean(precision_scores),
            'mcc': np.mean(mcc_scores)
        }

        roc.reset()
        prc.reset()
        accuracy.reset()
        f1.reset()
        precision.reset()
        mcc.reset()
        recall.reset()

    total_time = time.time() - start_time

    return {
        'results': results,
        'preprocessing_time': preprocessing_time,
        'training_time': training_time,
        'total_time': total_time,
        'feature_dim': n_feat,
        'gene_count': n_gene
    }


def compare_deepprofile_vs_original():
    """对比DeepProfile降维与原始方法的性能"""

    # 实验参数
    exp_file = 'ExpressionData.csv'
    tpy_file = 'network.csv'
    root_dir = '/root/code/CLVGAE/data'

    # 选择一个数据集进行测试
    test_dataset = 'Non-Specific Dataset/hESC/TFs500'
    exp_path = os.path.join(root_dir, test_dataset, exp_file)
    tpy_path = os.path.join(root_dir, test_dataset, tpy_file)

    sr = [0.6, 0.4]  # 训练/测试分割比例

    print("=" * 60)
    print("DeepProfile降维效果对比实验")
    print("=" * 60)

    # 运行原始方法实验
    print("\n1. 运行原始方法（无降维）...")
    original_results = run_experiment_with_deepprofile(
        exp_path, tpy_path, sr, use_deepprofile=False
    )

    # 运行DeepProfile降维实验
    print("\n2. 运行DeepProfile降维方法...")
    deepprofile_results = run_experiment_with_deepprofile(
        exp_path, tpy_path, sr, use_deepprofile=True,
        latent_dim=100, hidden_dims=[512, 256, 128], deepprofile_epochs=100
    )

    # 结果对比
    print("\n" + "=" * 60)
    print("实验结果对比")
    print("=" * 60)

    print(f"\n特征维度对比:")
    print(f"原始方法: {original_results['feature_dim']}")
    print(f"DeepProfile: {deepprofile_results['feature_dim']}")
    print(f"降维比例: {deepprofile_results['feature_dim'] / original_results['feature_dim']:.2%}")

    print(f"\n时间对比:")
    print(
        f"原始方法 - 预处理: {original_results['preprocessing_time']:.2f}s, 训练: {original_results['training_time']:.2f}s, 总计: {original_results['total_time']:.2f}s")
    print(
        f"DeepProfile - 预处理: {deepprofile_results['preprocessing_time']:.2f}s, 训练: {deepprofile_results['training_time']:.2f}s, 总计: {deepprofile_results['total_time']:.2f}s")

    print(f"\n性能指标对比:")
    ratios = [1, 4, 9, 19]
    for ratio in ratios:
        print(f"\n比例 {ratio}:")
        orig = original_results['results'][f'ratio_{ratio}']
        deep = deepprofile_results['results'][f'ratio_{ratio}']

        print(
            f"  AUROC: 原始 {orig['auroc']:.3f} vs DeepProfile {deep['auroc']:.3f} ({'↑' if deep['auroc'] > orig['auroc'] else '↓'})")
        print(
            f"  AUPRC: 原始 {orig['auprc']:.3f} vs DeepProfile {deep['auprc']:.3f} ({'↑' if deep['auprc'] > orig['auprc'] else '↓'})")
        print(
            f"  F1:    原始 {orig['f1']:.3f} vs DeepProfile {deep['f1']:.3f} ({'↑' if deep['f1'] > orig['f1'] else '↓'})")

    # 保存结果
    comparison_results = {
        'original': original_results,
        'deepprofile': deepprofile_results,
        'dataset': test_dataset,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    with open('deepprofile_comparison_results.json', 'w', encoding='UTF-8') as f:
        json.dump(comparison_results, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存到: deepprofile_comparison_results.json")


if __name__ == '__main__':
    compare_deepprofile_vs_original()