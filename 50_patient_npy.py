import os
import torch
import numpy as np

from build_dataset import SignalDataset

base_dir = r'D:\A-cv\Disease analysis\data'

all_samples = []  # 存储所有样本

for i in range(1, 51):
    patient_id = f"{i:02d}"

    csv_file = os.path.join(base_dir, 'csv', f'{patient_id}.csv')
    print(csv_file)
    wav_file = os.path.join(base_dir, 'wav', f'{patient_id}.wav')
    BP_file = os.path.join(base_dir, 'BP_label', f'{patient_id}_output.csv')

    if not all(os.path.exists(f) for f in [csv_file, wav_file, BP_file]):
        print(f"患者 {patient_id}: 文件缺失，跳过")
        continue

    dataset = SignalDataset(csv_file, wav_file, BP_file)

    # 提取该患者的所有样本
    for idx in range(len(dataset)):
        mel, wav, manual, sbp, dbp = dataset[idx]

        # 转换为 numpy 数组以便保存
        if isinstance(mel, torch.Tensor):
            mel = mel.numpy()
        if isinstance(wav, torch.Tensor):
            wav = wav.numpy()
        if isinstance(manual, torch.Tensor):
            manual = manual.numpy()
        if isinstance(sbp, torch.Tensor):
            sbp = sbp.item() if sbp.numel() == 1 else sbp.numpy()
        if isinstance(dbp, torch.Tensor):
            dbp = dbp.item() if dbp.numel() == 1 else dbp.numpy()

        all_samples.append({
            'patient_id': patient_id,
            'sample_idx': idx,
            'mel': mel,
            'wav': wav,
            'manual': manual,
            'sbp': sbp,
            'dbp': dbp
        })

    print(f"患者 {patient_id}: 提取 {len(dataset)} 个样本")

print(f"\n总计提取 {len(all_samples)} 个样本")

# 查看第1个样本
sample = all_samples[0]
print(f"第1个样本: 患者={sample['patient_id']}, SBP={sample['sbp']}, DBP={sample['dbp']}")

# ============================================================
# 保存为 .npy 文件
# ============================================================
save_path = r'D:\A-cv\Disease analysis\data\all_samples.npy'
np.save(save_path, all_samples)
print(f"\n所有样本已保存到: {save_path}")

# 验证保存的数据
loaded_samples = np.load(save_path, allow_pickle=True)
print(f"加载验证: 共 {len(loaded_samples)} 个样本")
print(
    f"加载后第1个样本: 患者={loaded_samples[0]['patient_id']}, SBP={loaded_samples[0]['sbp']}, DBP={loaded_samples[0]['dbp']}")
