import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from datetime import datetime
import os

from model import fusion_PCG_CoAttn, MultimodalBPModel
from main_fusion import ContrastiveAttentionBPModel


# ============================================================
# 自定义数据集类（从npy文件加载）
# ============================================================
class NumpyDataset(Dataset):
    """从npy文件加载数据的数据集"""

    def __init__(self, npy_path):
        self.samples = np.load(npy_path, allow_pickle=True)
        print(f"加载 {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        mel = torch.tensor(sample['mel'], dtype=torch.float32)
        wav = torch.tensor(sample['wav'], dtype=torch.float32)
        manual = torch.tensor(sample['manual'], dtype=torch.float32)
        sbp = sample['sbp']
        dbp = sample['dbp']
        return mel, wav, manual, sbp, dbp


# ============================================================
# 标签归一化包装器
# ============================================================
class NormalizedDataset:
    """对血压标签进行归一化的数据集包装器"""

    def __init__(self, dataset):
        self.dataset = dataset
        self.sbp_mean = None
        self.sbp_std = None
        self.dbp_mean = None
        self.dbp_std = None
        self._compute_stats()

    def _compute_stats(self):
        all_sbp = []
        all_dbp = []
        for i in range(len(self.dataset)):
            _, _, _, sbp, dbp = self.dataset[i]
            all_sbp.append(sbp)
            all_dbp.append(dbp)

        all_sbp = np.array(all_sbp)
        all_dbp = np.array(all_dbp)

        self.sbp_mean = all_sbp.mean()
        self.sbp_std = all_sbp.std()
        self.dbp_mean = all_dbp.mean()
        self.dbp_std = all_dbp.std()

        print(
            f"  标签统计 - SBP: μ={self.sbp_mean:.2f}, σ={self.sbp_std:.2f}; DBP: μ={self.dbp_mean:.2f}, σ={self.dbp_std:.2f}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        mel, wav, manual, sbp, dbp = self.dataset[idx]
        sbp = float(sbp) if isinstance(sbp, torch.Tensor) else sbp
        dbp = float(dbp) if isinstance(dbp, torch.Tensor) else dbp
        sbp_norm = (sbp - self.sbp_mean) / self.sbp_std
        dbp_norm = (dbp - self.dbp_mean) / self.dbp_std
        return mel, wav, manual, torch.tensor(sbp_norm, dtype=torch.float32), torch.tensor(dbp_norm,
                                                                                           dtype=torch.float32)

    def denormalize(self, sbp_norm, dbp_norm):
        sbp = sbp_norm * self.sbp_std + self.sbp_mean
        dbp = dbp_norm * self.dbp_std + self.dbp_mean
        return sbp, dbp


# ============================================================
# 训练函数
# ============================================================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_reg_loss = 0
    total_contrastive_loss = 0

    for mel, wav, manual, sbp_norm, dbp_norm in loader:
        mel = mel.to(device).float()
        wav = wav.to(device).float()
        manual = manual.to(device).float()
        target = torch.stack([sbp_norm, dbp_norm], dim=1).to(device).float()

        bp, contrastive_loss = model(mel, wav, manual, return_loss=True)
        reg_loss = criterion(bp, target).float()
        loss = reg_loss + 0.1 * contrastive_loss.float()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_reg_loss += reg_loss.item()
        total_contrastive_loss += contrastive_loss.item()

    return {
        'loss': total_loss / len(loader),
        'reg_loss': total_reg_loss / len(loader),
        'contrastive_loss': total_contrastive_loss / len(loader)
    }


def validate_with_predictions(model, loader, criterion, device, dataset_wrapper):
    model.eval()
    total_reg_loss = 0
    all_preds_norm = []
    all_targets_norm = []

    with torch.no_grad():
        for mel, wav, manual, sbp_norm, dbp_norm in loader:
            mel = mel.to(device).float()
            wav = wav.to(device).float()
            manual = manual.to(device).float()
            target_norm = torch.stack([sbp_norm, dbp_norm], dim=1).to(device).float()
            bp_norm = model(mel, wav, manual, return_loss=False)
            reg_loss = criterion(bp_norm, target_norm).float()
            total_reg_loss += reg_loss.item()
            all_preds_norm.append(bp_norm.cpu())
            all_targets_norm.append(target_norm.cpu())

    all_preds_norm = torch.cat(all_preds_norm, dim=0)
    all_targets_norm = torch.cat(all_targets_norm, dim=0)

    all_preds = []
    all_targets = []
    for i in range(len(all_preds_norm)):
        pred_sbp, pred_dbp = dataset_wrapper.denormalize(
            all_preds_norm[i, 0].item(), all_preds_norm[i, 1].item()
        )
        target_sbp, target_dbp = dataset_wrapper.denormalize(
            all_targets_norm[i, 0].item(), all_targets_norm[i, 1].item()
        )
        all_preds.append([pred_sbp, pred_dbp])
        all_targets.append([target_sbp, target_dbp])

    all_preds = torch.tensor(all_preds, dtype=torch.float32)
    all_targets = torch.tensor(all_targets, dtype=torch.float32)
    mae = torch.abs(all_preds - all_targets).mean(dim=0)

    return {
        'loss': total_reg_loss / len(loader),
        'mae_sbp': mae[0].item(),
        'mae_dbp': mae[1].item(),
        'predictions': all_preds,
        'targets': all_targets
    }


def validate_simple(model, loader, criterion, device, dataset_wrapper):
    results = validate_with_predictions(model, loader, criterion, device, dataset_wrapper)
    return {
        'loss': results['loss'],
        'mae_sbp': results['mae_sbp'],
        'mae_dbp': results['mae_dbp']
    }


# ============================================================
# 患者记录间验证（先按患者划分70%训练，再合并）
# ============================================================
def create_inter_recording_loaders(npy_path, output_dir, batch_size=8, num_epochs=50, device=None):
    """
    患者记录间验证：先将每个患者的70%数据划分为训练集，30%数据划分为测试集
    然后将所有患者的训练数据合并，所有患者的测试数据合并
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(output_dir, exist_ok=True)

    all_samples = np.load(npy_path, allow_pickle=True)

    # 获取所有患者ID
    patient_ids = sorted(set([s['patient_id'] for s in all_samples]))
    print(f"找到 {len(patient_ids)} 名患者")

    # 先按患者划分，收集每个患者的训练集和测试集
    train_samples = []
    test_samples = []
    # 保存每个患者的测试样本及其原始索引（用于按患者分割结果）
    patient_test_samples = {pid: [] for pid in patient_ids}

    patient_stats = []

    for patient_id in patient_ids:
        # 获取该患者的所有样本（按原始顺序）
        patient_data = [s for s in all_samples if s['patient_id'] == patient_id]
        total_samples = len(patient_data)
        train_size = int(0.7 * total_samples)

        # 确保能被 batch_size 整除
        train_size = (train_size // 8) * 8
        test_size = ((total_samples - train_size) // 8) * 8

        # 按顺序划分（保持时序关系）
        patient_train = patient_data[:train_size]
        patient_test = patient_data[train_size:train_size + test_size]

        # 记录每个患者的测试样本（带原始索引）
        for idx, s in enumerate(patient_test):
            patient_test_samples[patient_id].append({
                'original_idx': train_size + idx,
                'sample': s
            })

        train_samples.extend(patient_train)
        test_samples.extend(patient_test)

        patient_stats.append({
            'patient_id': patient_id,
            'total_samples': total_samples,
            'train_samples': len(patient_train),
            'test_samples': len(patient_test),
            'discarded_samples': total_samples - len(patient_train) - len(patient_test)
        })

        print(
            f"患者 {patient_id}: 总={total_samples}, 训练={len(patient_train)}, 测试={len(patient_test)}, 丢弃={total_samples - len(patient_train) - len(patient_test)}")

    print(f"\n合并后训练集总样本数: {len(train_samples)}")
    print(f"合并后测试集总样本数: {len(test_samples)}")
    print(f"总丢弃样本数: {len(all_samples) - len(train_samples) - len(test_samples)}")

    # 保存患者统计信息
    stats_df = pd.DataFrame(patient_stats)
    stats_df.to_csv(os.path.join(output_dir, 'patient_split_stats.csv'), index=False)

    # 创建数据集
    class RecordDataset(Dataset):
        def __init__(self, samples):
            self.samples = samples

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            s = self.samples[idx]
            mel = torch.tensor(s['mel'], dtype=torch.float32)
            wav = torch.tensor(s['wav'], dtype=torch.float32)
            manual = torch.tensor(s['manual'], dtype=torch.float32)
            sbp = torch.tensor(s['sbp'], dtype=torch.float32)
            dbp = torch.tensor(s['dbp'], dtype=torch.float32)
            return mel, wav, manual, sbp, dbp

    raw_train_dataset = RecordDataset(train_samples)
    raw_test_dataset = RecordDataset(test_samples)

    # 归一化（使用训练集的统计量）
    all_sbp_train = []
    all_dbp_train = []
    for i in range(len(raw_train_dataset)):
        _, _, _, sbp, dbp = raw_train_dataset[i]
        all_sbp_train.append(sbp.item() if isinstance(sbp, torch.Tensor) else sbp)
        all_dbp_train.append(dbp.item() if isinstance(dbp, torch.Tensor) else dbp)

    sbp_mean = np.mean(all_sbp_train)
    sbp_std = np.std(all_sbp_train)
    dbp_mean = np.mean(all_dbp_train)
    dbp_std = np.std(all_dbp_train)

    print(f"\n训练集标签统计 - SBP: μ={sbp_mean:.2f}, σ={sbp_std:.2f}; DBP: μ={dbp_mean:.2f}, σ={dbp_std:.2f}")

    class NormalizedRecordDataset:
        def __init__(self, dataset, sbp_mean, sbp_std, dbp_mean, dbp_std):
            self.dataset = dataset
            self.sbp_mean = sbp_mean
            self.sbp_std = sbp_std
            self.dbp_mean = dbp_mean
            self.dbp_std = dbp_std

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            mel, wav, manual, sbp, dbp = self.dataset[idx]
            sbp = float(sbp) if isinstance(sbp, torch.Tensor) else sbp
            dbp = float(dbp) if isinstance(dbp, torch.Tensor) else dbp
            sbp_norm = (sbp - self.sbp_mean) / self.sbp_std
            dbp_norm = (dbp - self.dbp_mean) / self.dbp_std
            return mel, wav, manual, torch.tensor(sbp_norm, dtype=torch.float32), torch.tensor(dbp_norm,
                                                                                               dtype=torch.float32)

        def denormalize(self, sbp_norm, dbp_norm):
            sbp = sbp_norm * self.sbp_std + self.sbp_mean
            dbp = dbp_norm * self.dbp_std + self.dbp_mean
            return sbp, dbp

    normalized_train_dataset = NormalizedRecordDataset(raw_train_dataset, sbp_mean, sbp_std, dbp_mean, dbp_std)
    normalized_test_dataset = NormalizedRecordDataset(raw_test_dataset, sbp_mean, sbp_std, dbp_mean, dbp_std)

    # 创建数据加载器
    train_loader = DataLoader(normalized_train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(normalized_test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"\n训练集: {len(train_loader.dataset)} 样本, {len(train_loader)} 批次")
    print(f"测试集: {len(test_loader.dataset)} 样本, {len(test_loader)} 批次")

    # 创建模型
    model = MultimodalBPModel().to(device)
    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    best_val_loss = float('inf')
    best_epoch = 0
    train_history = []

    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)

    for epoch in range(num_epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = validate_simple(model, test_loader, criterion, device, normalized_test_dataset)
        scheduler.step(val_metrics['loss'])

        train_history.append({
            'epoch': epoch + 1,
            'train_loss': train_metrics['loss'],
            'train_reg_loss': train_metrics['reg_loss'],
            'train_contrastive_loss': train_metrics['contrastive_loss'],
            'val_loss': val_metrics['loss'],
            'val_mae_sbp': val_metrics['mae_sbp'],
            'val_mae_dbp': val_metrics['mae_dbp']
        })

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_metrics['loss']:.4f}, "
                  f"Val MAE SBP: {val_metrics['mae_sbp']:.2f}, DBP: {val_metrics['mae_dbp']:.2f}")

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(output_dir, 'best_model.pth'))
            print(f"  ✅ 保存最佳模型 (验证损失: {best_val_loss:.4f})")

    # 最终评估
    model.load_state_dict(torch.load(os.path.join(output_dir, 'best_model.pth')))
    final_results = validate_with_predictions(model, test_loader, criterion, device, normalized_test_dataset)

    # 保存整体测试结果
    results_df = pd.DataFrame({
        'sample_id': range(len(final_results['targets'])),
        'true_sbp': final_results['targets'][:, 0].numpy(),
        'true_dbp': final_results['targets'][:, 1].numpy(),
        'pred_sbp': final_results['predictions'][:, 0].numpy(),
        'pred_dbp': final_results['predictions'][:, 1].numpy(),
        'abs_error_sbp': np.abs(final_results['predictions'][:, 0] - final_results['targets'][:, 0]).numpy(),
        'abs_error_dbp': np.abs(final_results['predictions'][:, 1] - final_results['targets'][:, 1]).numpy()
    })
    results_df.to_csv(os.path.join(output_dir, 'test_results.csv'), index=False)

    # ============================================================
    # 按患者划分保存预测结果
    # ============================================================
    print("\n" + "=" * 60)
    print("按患者保存预测结果")
    print("=" * 60)

    # 创建按患者保存的目录
    patient_results_dir = os.path.join(output_dir, 'patient_results')
    os.makedirs(patient_results_dir, exist_ok=True)

    # 需要重新获取测试集的样本顺序（与 final_results 对应）
    # 由于测试集是合并的，我们需要知道每个预测结果属于哪个患者
    test_samples_list = test_samples  # 测试集样本列表（按顺序）

    patient_results = {}
    for pid in patient_ids:
        patient_results[pid] = {
            'true_sbp': [],
            'true_dbp': [],
            'pred_sbp': [],
            'pred_dbp': [],
            'abs_error_sbp': [],
            'abs_error_dbp': []
        }

    # 将预测结果按患者分组
    for i, sample in enumerate(test_samples_list):
        pid = sample['patient_id']
        patient_results[pid]['true_sbp'].append(final_results['targets'][i, 0].item())
        patient_results[pid]['true_dbp'].append(final_results['targets'][i, 1].item())
        patient_results[pid]['pred_sbp'].append(final_results['predictions'][i, 0].item())
        patient_results[pid]['pred_dbp'].append(final_results['predictions'][i, 1].item())
        patient_results[pid]['abs_error_sbp'].append(
            final_results['predictions'][i, 0].item() - final_results['targets'][i, 0].item())
        patient_results[pid]['abs_error_dbp'].append(
            final_results['predictions'][i, 1].item() - final_results['targets'][i, 1].item())

    # 保存每个患者的预测结果
    patient_mae_list = []
    for pid in patient_ids:
        if len(patient_results[pid]['true_sbp']) > 0:
            df_patient = pd.DataFrame({
                'sample_id': range(len(patient_results[pid]['true_sbp'])),
                'true_sbp': patient_results[pid]['true_sbp'],
                'true_dbp': patient_results[pid]['true_dbp'],
                'pred_sbp': patient_results[pid]['pred_sbp'],
                'pred_dbp': patient_results[pid]['pred_dbp'],
                'error_sbp': patient_results[pid]['abs_error_sbp'],
                'error_dbp': patient_results[pid]['abs_error_dbp'],
                'abs_error_sbp': np.abs(patient_results[pid]['abs_error_sbp']),
                'abs_error_dbp': np.abs(patient_results[pid]['abs_error_dbp'])
            })
            df_patient.to_csv(os.path.join(patient_results_dir, f'results_{pid}.csv'), index=False)

            # 计算每个患者的MAE
            mae_sbp = np.mean(np.abs(patient_results[pid]['abs_error_sbp']))
            mae_dbp = np.mean(np.abs(patient_results[pid]['abs_error_dbp']))
            patient_mae_list.append({
                'patient_id': pid,
                'test_samples': len(patient_results[pid]['true_sbp']),
                'mae_sbp': mae_sbp,
                'mae_dbp': mae_dbp
            })
            print(
                f"患者 {pid}: 测试样本={len(patient_results[pid]['true_sbp'])}, SBP MAE={mae_sbp:.2f}, DBP MAE={mae_dbp:.2f}")

    # 保存患者MAE汇总
    patient_mae_df = pd.DataFrame(patient_mae_list)
    patient_mae_df.to_csv(os.path.join(output_dir, 'patient_mae_summary.csv'), index=False)

    print(f"\n患者预测结果已保存到: {patient_results_dir}")
    print(f"患者MAE汇总已保存到: {os.path.join(output_dir, 'patient_mae_summary.csv')}")

    # 保存训练历史
    history_df = pd.DataFrame(train_history)
    history_df.to_csv(os.path.join(output_dir, 'training_history.csv'), index=False)

    # 保存训练摘要
    summary_df = pd.DataFrame([{
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'final_test_mae_sbp': final_results['mae_sbp'],
        'final_test_mae_dbp': final_results['mae_dbp'],
        'total_epochs': num_epochs,
        'batch_size': batch_size,
        'train_samples': len(train_loader.dataset),
        'test_samples': len(test_loader.dataset),
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])
    summary_df.to_csv(os.path.join(output_dir, 'training_summary.csv'), index=False)

    print("\n" + "=" * 60)
    print("训练完成")
    print("=" * 60)
    print(f"最佳轮数: Epoch {best_epoch}")
    print(f"整体测试集 SBP MAE: {final_results['mae_sbp']:.2f} mmHg")
    print(f"整体测试集 DBP MAE: {final_results['mae_dbp']:.2f} mmHg")
    print(f"\n结果已保存到: {output_dir}")

    return model, final_results


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    npy_path = r'D:\A-cv\Disease analysis\data\all_samples.npy'
    output_dir = r'D:\A-cv\Disease analysis\result\患者记录间'

    # 患者记录间验证
    model, results = create_inter_recording_loaders(npy_path, output_dir, batch_size=128, num_epochs=50)
