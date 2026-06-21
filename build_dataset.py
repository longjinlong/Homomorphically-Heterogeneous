import torch
from torch.utils.data import Dataset, Subset
import numpy as np
import BP_label as BP_label
from mian_Manual import PCG_Manual
from signal_feature import AUDIODataset_mel, AUDIODataset_wav


class SignalDataset(Dataset):
    """包含Mel谱图、原始波形、手工特征的多模态数据集"""

    def __init__(self, csv_file, wav_file, BP_file):
        """
        :param csv_file: CSV分割文件路径
        :param wav_file: WAV音频文件路径
        :param BP_file: 血压标签文件路径
        """
        # 25. 加载Mel谱图数据集
        self.audio_dataset_mel = AUDIODataset_mel(csv_file, wav_file)

        # 3. 加载原始波形数据集
        self.audio_dataset_wav = AUDIODataset_wav(csv_file, wav_file)

        # 15. 提取手工特征
        pcg_manual = PCG_Manual(csv_file, wav_file)
        self.audio_dataset_manual = pcg_manual.get_concatenated_features()  # (n, 78)

        # 4. 加载血压标签
        bp_labels = BP_label.BP_label(BP_file)
        self.sbp_labels = bp_labels.SBP_label()
        self.dbp_labels = bp_labels.DBP_label()

        # 5. 计算所有数据源的最小公共长度
        mel_len = len(self.audio_dataset_mel)
        wav_len = len(self.audio_dataset_wav)
        manual_len = self.audio_dataset_manual.shape[0] if hasattr(self.audio_dataset_manual, 'shape') else len(
            self.audio_dataset_manual)
        sbp_len = len(self.sbp_labels)
        dbp_len = len(self.dbp_labels)

        # 取所有数据源的最小长度
        self.min_length = min(mel_len, wav_len, manual_len, sbp_len, dbp_len)

        # 确保数据集长度是16的倍数（方便后续批处理）
        self.min_length = self.min_length - (self.min_length % 16)

        # print(f"数据源长度: Mel={mel_len}, Wav={wav_len}, Manual={manual_len}, SBP={sbp_len}, DBP={dbp_len}")
        # print(f"对齐后长度: {self.min_length}")

        # 6. 截断所有数据集到相同长度
        self.audio_dataset_mel = Subset(self.audio_dataset_mel, range(self.min_length))
        self.audio_dataset_wav = Subset(self.audio_dataset_wav, range(self.min_length))

        # 手工特征截断
        self.audio_dataset_manual = self.audio_dataset_manual[:self.min_length]

        # 标签截断并转换为张量
        self.sbp_labels = torch.tensor(self.sbp_labels[:self.min_length], dtype=torch.float32)
        self.dbp_labels = torch.tensor(self.dbp_labels[:self.min_length], dtype=torch.float32)

        # 7. 数据验证
        self._validate_data()

    def _validate_data(self):
        """验证数据维度和类型"""
        # 检查Mel谱图维度
        sample_mel = self.audio_dataset_mel[0]
        if sample_mel.dim() == 2:
            print()
        elif sample_mel.dim() == 3:
            print()

        # 检查Wav维度
        sample_wav = self.audio_dataset_wav[0]
        # print(f"Wav信号形状: {sample_wav.shape}")

        # 检查手工特征维度
        # print(f"手工特征形状: {self.audio_dataset_manual.shape}")

        # 检查标签
        # print(f"SBP标签范围: [{self.sbp_labels.min():.1f}, {self.sbp_labels.max():.1f}]")
        # print(f"DBP标签范围: [{self.dbp_labels.min():.1f}, {self.dbp_labels.max():.1f}]")

        # 检查是否有NaN或Inf
        assert not torch.isnan(self.sbp_labels).any(), "SBP标签存在NaN值"
        assert not torch.isnan(self.dbp_labels).any(), "DBP标签存在NaN值"
        assert not np.isnan(self.audio_dataset_manual).any(), "手工特征存在NaN值"

    def __len__(self):
        return self.min_length

    def __getitem__(self, idx):
        """
        返回格式：
        (mel_spec, wav_signal, manual_features, sbp_label, dbp_label)
        """
        # 获取Mel谱图
        audio_mel = self.audio_dataset_mel[idx]
        if audio_mel.dim() == 2:
            audio_mel = audio_mel.unsqueeze(0)  # (25, T, F)

        # 获取原始波形
        audio_wav = self.audio_dataset_wav[idx]
        # if audio_wav.dim() == 25:
        #     print("wu")
        #  audio_wav = audio_wav.unsqueeze(0)  # (25, time)

        # 获取手工特征
        manual_features = torch.tensor(self.audio_dataset_manual[idx], dtype=torch.float32)

        # 获取标签
        sbp = self.sbp_labels[idx]
        dbp = self.dbp_labels[idx]

        return audio_mel, audio_wav, manual_features, sbp, dbp


# ============================================================
# 数据加载器工厂函数
# ============================================================

def create_dataloaders(csv_file, wav_file, BP_file,
                       batch_size=16,
                       train_ratio=0.7,
                       val_ratio=0.15,
                       shuffle=True,
                       num_workers=0):
    """
    创建训练、验证、测试数据加载器

    Args:
        csv_file: CSV分割文件路径
        wav_file: WAV音频文件路径
        BP_file: 血压标签文件路径
        batch_size: 批次大小
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        shuffle: 是否打乱数据
        num_workers: 并行工作线程数

    Returns:
        train_loader, val_loader, test_loader
    """
    # 创建数据集
    dataset = SignalDataset(csv_file, wav_file, BP_file)

    # 计算数据集划分
    dataset_size = len(dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = int(val_ratio * dataset_size)
    test_size = dataset_size - train_size - val_size

    # 划分索引
    indices = list(range(dataset_size))
    if shuffle:
        np.random.seed(42)
        np.random.shuffle(indices)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    # 创建子数据集
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    print(f"数据集划分: 训练={train_size}, 验证={val_size}, 测试={test_size}")

    return train_loader, val_loader, test_loader


# ============================================================
# 测试代码
# ============================================================

if __name__ == '__main__':
    csv_file = r'D:\A-cv\Disease analysis\data\csv\01.csv'
    wav_file = r'D:\A-cv\Disease analysis\data\wav\01.wav'
    BP_file = r'D:\A-cv\Disease analysis\data\BP_label\01_output.csv'

    # 测试基础数据集
    print("=" * 60)
    print("测试多模态数据集")
    print("=" * 60)

    dataset = SignalDataset(csv_file, wav_file, BP_file)
    print(f"数据集长度: {len(dataset)}")

    # 获取一个样本
    mel, wav, manual, sbp, dbp = dataset[0]
    print(f"Mel谱图形状: {mel.shape}")
    print(f"Wav信号形状: {wav.shape}")
    print(f"手工特征形状: {manual.shape}")
    print(f"SBP: {sbp:.2f}, DBP: {dbp:.2f}")

    # 测试数据加载器
    print("\n" + "=" * 60)
    print("测试数据加载器")
    print("=" * 60)

    train_loader, val_loader, test_loader = create_dataloaders(
        csv_file, wav_file, BP_file,
        batch_size=16,
        num_workers=0
    )

    # 遍历一个批次
    for mel, wav, manual, sbp, dbp in train_loader:
        print(f"批次Mel谱图形状: {mel.shape}")
        print(f"批次Wav信号形状: {wav.shape}")
        print(f"批次手工特征形状: {manual.shape}")
        print(f"批次SBP形状: {sbp.shape}")
        print(f"批次DBP形状: {dbp.shape}")
        break
