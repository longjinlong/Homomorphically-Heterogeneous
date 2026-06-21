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
        print(f"Forward pass successful: bp={bp.shape}")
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
# 留一法交叉验证（每次用1名患者测试，49名患者训练）
# ============================================================
def leave_one_out_cross_validation(npy_path, output_dir, batch_size=8, num_epochs=50, device=None):
    """
    留一法交叉验证：每次选取1名患者作为测试集，其余49名患者作为训练集，循环50次
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(output_dir, exist_ok=True)

    all_samples = np.load(npy_path, allow_pickle=True)

    # 获取所有患者ID
    patient_ids = sorted(set([s['patient_id'] for s in all_samples]))
    print(f"找到 {len(patient_ids)} 名患者")
    print(f"将进行留一法交叉验证，共 {len(patient_ids)} 次训练")

    # 存储每次验证的结果
    all_results = []

    # 创建按患者保存预测结果的目录
    predictions_dir = os.path.join(output_dir, 'predictions')
    os.makedirs(predictions_dir, exist_ok=True)

    for test_patient_id in patient_ids:
        print(f"\n{'=' * 70}")
        print(f"测试患者: {test_patient_id} (训练集: 其他49名患者)")
        print(f"{'=' * 70}")

        # 划分训练集和测试集
        train_samples = []
        test_samples = []

        for patient_id in patient_ids:
            patient_data = [s for s in all_samples if s['patient_id'] == patient_id]

            if patient_id == test_patient_id:
                # 测试集：该患者的所有数据
                test_samples.extend(patient_data)
                test_sample_count = len(patient_data)
            else:
                # 训练集：其他患者的所有数据
                train_samples.extend(patient_data)

        print(f"训练集样本数: {len(train_samples)}")
        print(f"测试集样本数: {len(test_samples)}")

        # 确保训练集和测试集能被 batch_size 整除
        train_size = (len(train_samples) // 8) * 8
        test_size = (len(test_samples) // 8) * 8

        train_samples = train_samples[:train_size]
        test_samples = test_samples[:test_size]

        print(f"调整后训练集: {len(train_samples)} 样本")
        print(f"调整后测试集: {len(test_samples)} 样本")

        # 创建数据集
        class CrossValDataset(Dataset):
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

        raw_train_dataset = CrossValDataset(train_samples)
        raw_test_dataset = CrossValDataset(test_samples)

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

        print(f"训练集标签统计 - SBP: μ={sbp_mean:.2f}, σ={sbp_std:.2f}")

        class NormalizedCrossValDataset:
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

        normalized_train_dataset = NormalizedCrossValDataset(raw_train_dataset, sbp_mean, sbp_std, dbp_mean, dbp_std)
        normalized_test_dataset = NormalizedCrossValDataset(raw_test_dataset, sbp_mean, sbp_std, dbp_mean, dbp_std)

        # 创建数据加载器
        train_loader = DataLoader(normalized_train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        test_loader = DataLoader(normalized_test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        # 创建模型
        model = MultimodalBPModel().to(device)
        criterion = nn.SmoothL1Loss(beta=1.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

        best_val_loss = float('inf')
        best_epoch = 0

        print("\n开始训练...")
        for epoch in range(num_epochs):
            train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
            val_metrics = validate_simple(model, test_loader, criterion, device, normalized_test_dataset)
            scheduler.step(val_metrics['loss'])

            if (epoch + 1) % 1 == 0:
                print(f"  Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {train_metrics['loss']:.4f}, "
                      f"Val MAE SBP: {val_metrics['mae_sbp']:.2f}, DBP: {val_metrics['mae_dbp']:.2f}")

            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                best_epoch = epoch + 1

        # 最终评估
        model.load_state_dict(
            torch.load(os.path.join(output_dir, f'best_model_{test_patient_id}.pth'))) if os.path.exists(
            os.path.join(output_dir, f'best_model_{test_patient_id}.pth')) else None
        final_results = validate_with_predictions(model, test_loader, criterion, device, normalized_test_dataset)

        # 保存该患者的预测结果
        results_df = pd.DataFrame({
            'sample_id': range(len(final_results['targets'])),
            'true_sbp': final_results['targets'][:, 0].numpy(),
            'true_dbp': final_results['targets'][:, 1].numpy(),
            'pred_sbp': final_results['predictions'][:, 0].numpy(),
            'pred_dbp': final_results['predictions'][:, 1].numpy(),
            'abs_error_sbp': np.abs(final_results['predictions'][:, 0] - final_results['targets'][:, 0]).numpy(),
            'abs_error_dbp': np.abs(final_results['predictions'][:, 1] - final_results['targets'][:, 1]).numpy()
        })
        results_df.to_csv(os.path.join(predictions_dir, f'results_{test_patient_id}.csv'), index=False)

        # 保存模型
        torch.save(model.state_dict(), os.path.join(output_dir, f'best_model_{test_patient_id}.pth'))

        # 记录结果
        all_results.append({
            'test_patient_id': test_patient_id,
            'test_samples': len(test_samples),
            'train_samples': len(train_samples),
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'test_mae_sbp': final_results['mae_sbp'],
            'test_mae_dbp': final_results['mae_dbp']
        })

        print(
            f"\n患者 {test_patient_id} 测试完成: SBP MAE = {final_results['mae_sbp']:.2f} mmHg, DBP MAE = {final_results['mae_dbp']:.2f} mmHg")

    # ============================================================
    # 汇总所有结果
    # ============================================================
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(output_dir, 'leave_one_out_results.csv'), index=False)

    print("\n" + "=" * 70)
    print("留一法交叉验证完成")
    print("=" * 70)
    print(f"平均 SBP MAE: {results_df['test_mae_sbp'].mean():.2f} ± {results_df['test_mae_sbp'].std():.2f} mmHg")
    print(f"平均 DBP MAE: {results_df['test_mae_dbp'].mean():.2f} ± {results_df['test_mae_dbp'].std():.2f} mmHg")
    print(f"SBP MAE 范围: [{results_df['test_mae_sbp'].min():.2f}, {results_df['test_mae_sbp'].max():.2f}]")
    print(f"DBP MAE 范围: [{results_df['test_mae_dbp'].min():.2f}, {results_df['test_mae_dbp'].max():.2f}]")

    # 找出表现最差和最好的患者
    worst_idx = results_df['test_mae_sbp'].idxmax()
    best_idx = results_df['test_mae_sbp'].idxmin()
    print(
        f"\n表现最差的患者: {results_df.loc[worst_idx, 'test_patient_id']} (SBP MAE: {results_df.loc[worst_idx, 'test_mae_sbp']:.2f} mmHg)")
    print(
        f"表现最好的患者: {results_df.loc[best_idx, 'test_patient_id']} (SBP MAE: {results_df.loc[best_idx, 'test_mae_sbp']:.2f} mmHg)")

    return results_df


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    npy_path = r'D:\A-cv\Disease analysis\data\all_samples.npy'
    output_dir = r'D:\A-cv\Disease analysis\result\患者个体间'

    # 留一法交叉验证（患者个体间验证）
    results = leave_one_out_cross_validation(npy_path, output_dir, batch_size=32, num_epochs=50)
