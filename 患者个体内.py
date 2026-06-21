import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, Dataset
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
# 模型定义
# ============================================================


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
# 单患者训练函数
# ============================================================
def train_single_patient(patient_id, npy_path, output_dir, batch_size=8, num_epochs=50, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 60}")
    print(f"训练患者 {patient_id}")
    print(f"{'=' * 60}")

    all_samples = np.load(npy_path, allow_pickle=True)
    patient_samples = [s for s in all_samples if s['patient_id'] == patient_id]

    if len(patient_samples) == 0:
        print(f"错误: 未找到患者 {patient_id} 的数据")
        return None

    print(f"患者 {patient_id}: {len(patient_samples)} 个样本")

    class PatientDataset(Dataset):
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

    raw_dataset = PatientDataset(patient_samples)
    normalized_dataset = NormalizedDataset(raw_dataset)

    dataset_size = len(normalized_dataset)
    train_size = int(0.7 * dataset_size)

    # 强制训练集和测试集能被 batch_size 整除
    batch_size = 8
    train_size = (train_size // batch_size) * batch_size
    test_size = ((dataset_size - train_size) // batch_size) * batch_size

    # 生成随机索引
    indices = list(range(dataset_size))
    np.random.seed(42)
    np.random.shuffle(indices)

    # 按调整后的大小划分
    train_indices = sorted(indices[:train_size])
    test_indices = sorted(indices[train_size:train_size + test_size])

    train_dataset = Subset(normalized_dataset, train_indices)
    test_dataset = Subset(normalized_dataset, test_indices)

    print(f"原始数据集大小: {dataset_size}")
    print(f"训练集大小: {len(train_dataset)} (可被 {batch_size} 整除)")
    print(f"测试集大小: {len(test_dataset)} (可被 {batch_size} 整除)")
    print(f"丢弃样本数: {dataset_size - train_size - test_size}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"训练集: {len(train_dataset)} 样本, 测试集: {len(test_dataset)} 样本")

    model = MultimodalBPModel().to(device)
    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    best_val_loss = float('inf')
    best_epoch = 0

    for epoch in range(num_epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = validate_simple(model, test_loader, criterion, device, normalized_dataset)
        scheduler.step(val_metrics['loss'])

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_metrics['loss']:.4f}, "
                  f"Val MAE SBP: {val_metrics['mae_sbp']:.2f}, DBP: {val_metrics['mae_dbp']:.2f}")

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(output_dir, f'best_model_{patient_id}.pth'))

    model.load_state_dict(torch.load(os.path.join(output_dir, f'best_model_{patient_id}.pth')))
    final_results = validate_with_predictions(model, test_loader, criterion, device, normalized_dataset)

    results_df = pd.DataFrame({
        'sample_id': range(len(final_results['targets'])),
        'true_sbp': final_results['targets'][:, 0].numpy(),
        'true_dbp': final_results['targets'][:, 1].numpy(),
        'pred_sbp': final_results['predictions'][:, 0].numpy(),
        'pred_dbp': final_results['predictions'][:, 1].numpy(),
        'abs_error_sbp': np.abs(final_results['predictions'][:, 0] - final_results['targets'][:, 0]).numpy(),
        'abs_error_dbp': np.abs(final_results['predictions'][:, 1] - final_results['targets'][:, 1]).numpy()
    })
    results_df.to_csv(os.path.join(output_dir, f'results_{patient_id}.csv'), index=False)

    summary = {
        'patient_id': patient_id,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'test_mae_sbp': final_results['mae_sbp'],
        'test_mae_dbp': final_results['mae_dbp'],
        'train_samples': len(train_dataset),
        'test_samples': len(test_dataset)
    }

    print(
        f"\n患者 {patient_id} 训练完成: SBP MAE = {final_results['mae_sbp']:.2f} mmHg, DBP MAE = {final_results['mae_dbp']:.2f} mmHg")

    return summary


# ============================================================
# 批量训练所有患者
# ============================================================
def train_all_patients(npy_path, output_dir, patient_list=None, batch_size=8, num_epochs=50):
    os.makedirs(output_dir, exist_ok=True)

    if patient_list is None:
        patient_list = [f"{i:02d}" for i in range(1, 51)]

    all_summaries = []

    for patient_id in patient_list:
        summary = train_single_patient(patient_id, npy_path, output_dir, batch_size, num_epochs)
        if summary:
            all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(os.path.join(output_dir, 'all_patients_summary.csv'), index=False)

    print("\n" + "=" * 60)
    print("所有患者训练完成")
    print("=" * 60)
    print(f"平均 SBP MAE: {summary_df['test_mae_sbp'].mean():.2f} ± {summary_df['test_mae_sbp'].std():.2f} mmHg")
    print(f"平均 DBP MAE: {summary_df['test_mae_dbp'].mean():.2f} ± {summary_df['test_mae_dbp'].std():.2f} mmHg")

    return summary_df


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    npy_path = r'D:\A-cv\Disease analysis\data\all_samples.npy'
    output_dir = r'D:\A-cv\Disease analysis\result\患者个体内'

    # 训练全部50名患者
    summary = train_all_patients(npy_path, output_dir, batch_size=8, num_epochs=50)
