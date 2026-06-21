import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveAttentionBPModel(nn.Module):
    """对比学习"""

    def __init__(self, fused_dim=32, manual_dim=78, projection_dim=64, num_heads=4):
        super().__init__()

        # 投影头
        self.fused_projector = nn.Linear(fused_dim, projection_dim)
        self.manual_projector = nn.Linear(manual_dim, projection_dim)

        # 跨模态注意力
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=projection_dim,
            num_heads=num_heads
        )

        # 回归头
        self.regression = nn.Sequential(
            nn.Linear(projection_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2)
        )

        self.temperature = 0.07

    def forward(self, fused_features, manual_features, return_loss=True):
        batch_size = fused_features.shape[0]

        # 投影
        fused_proj = self.fused_projector(fused_features)  # (batch, dim)
        manual_proj = self.manual_projector(manual_features)  # (batch, dim)

        # 归一化（用于对比损失）
        fused_norm = F.normalize(fused_proj, dim=1)
        manual_norm = F.normalize(manual_proj, dim=1)

        # 对比损失
        similarity = torch.matmul(fused_norm, manual_norm.T) / self.temperature
        labels = torch.arange(batch_size, device=fused_features.device)
        contrastive_loss = F.cross_entropy(similarity, labels)

        # ============================================================
        # 跨模态注意力融合（兼容旧版：需要 (seq, batch, dim) 格式）
        # ============================================================
        # 转换为 (seq, batch, dim) 格式，其中 seq=25
        fused_seq = fused_proj.unsqueeze(0)  # (25, batch, dim)
        manual_seq = manual_proj.unsqueeze(0)  # (25, batch, dim)

        # 双向交叉注意力
        fused_attended, _ = self.cross_attention(fused_seq, manual_seq, manual_seq)
        manual_attended, _ = self.cross_attention(manual_seq, fused_seq, fused_seq)

        # 转换回 (batch, dim)
        fused_attended = fused_attended.squeeze(0)  # (batch, dim)
        manual_attended = manual_attended.squeeze(0)  # (batch, dim)

        # 融合
        combined = torch.cat([fused_attended, manual_attended], dim=1)
        bp = self.regression(combined)

        if return_loss:
            return bp, contrastive_loss
        return bp


