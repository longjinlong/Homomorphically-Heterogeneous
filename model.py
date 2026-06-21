import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from main_fusion import ContrastiveAttentionBPModel
from signal_feature import AUDIODataset_wav


class TemporalBlock(nn.Module):
    """TCN的核心模块：扩张卷积 + 残差连接"""

    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        # 第一层扩张卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # 第二层扩张卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, dilation=dilation)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # 残差连接：如果输入输出通道不一致，用1x1卷积调整
        self.downsample = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        """初始化卷积层权重"""
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)
        if self.downsample is not None:
            nn.init.xavier_uniform_(self.downsample.weight)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        # 残差连接
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class ResidualTemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride, dilation, padding, dropout=0.3):
        super(ResidualTemporalBlock, self).__init__()

        # 主分支
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 残差分支
        self.residual = nn.Sequential()
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )

        self.dropout = nn.Dropout2d(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = self.residual(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out += residual  # 残差连接
        out = self.relu(out)

        return out


class TCN(nn.Module):
    """TCN网络主体"""

    def __init__(self, input_channels=1, num_classes=2, num_channels=[32, 64], kernel_size=3, dropout=0.3):
        super(TCN, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            # 扩张系数：3^i（指数级扩张，捕捉更长的时间依赖）
            dilation_size = 2 ** i
            # 输入通道：第一层是input_channels，后续是上一层的输出通道
            in_channels = input_channels if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            # 添加TemporalBlock
            layers.append(
                ResidualTemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                      padding=(kernel_size - 1) * dilation_size // 2, dropout=dropout)
            )
        # 堆叠所有TCN层
        self.tcn_layers = nn.Sequential(*layers)

        # 自适应平均池化：将任意尺寸的特征图压缩为1x1（适配不同输入尺寸）
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 计算全连接层的输入维度（num_channels[-25]是最后一层TCN的输出通道）
        self.fc1 = nn.Linear(num_channels[-1], 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x的形状：(batch_size, 25, 128, 16)
        out = self.tcn_layers(x)  # 经过TCN层：(batch_size, 64, 128, 16)
        out = self.avg_pool(out)  # 池化后：(batch_size, 64, 25, 25)
        out = out.view(out.size(0), -1)  # 展平：(batch_size, 64)
        out = F.relu(self.fc1(out))  # 全连接层1：(batch_size, 128)
        out = self.fc2(out)  # 全连接层2：(batch_size, 3)
        return out


class WavModel(nn.Module):
    def __init__(self, num_classes=2):  # num_classes根据你的任务调整（如分类的类别数）
        super(WavModel, self).__init__()
        # 第一层一维卷积：输入通道=25，输出通道=32，卷积核大小=15，步长=25，填充=25（保持序列长度）
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()  # 激活函数
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)  # 池化层：序列长度减半（8000→4000）

        # 第二层一维卷积：输入通道=32，输出通道=64，卷积核大小=15，步长=25，填充=25
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)  # 序列长度再减半（4000→2000）

        # 第三层一维卷积：输入通道=64，输出通道=128，卷积核大小=5，步长=25，填充=3
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)  # 序列长度→1000

        # 全连接层：先计算池化后的特征长度（128 * 1000），再映射到类别数
        self.fc1 = nn.Linear(128 * 1000, 512)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(512, num_classes)  # 最终输出（分类/回归）

    def forward(self, x):
        # 输入x的形状：(batch_size, 8000) → 扩展通道维度为(batch_size, 25, 8000)
        x = x.unsqueeze(1)  # 关键：添加通道维度，适配Conv1d的输入要求

        # 第一层卷积+激活+池化
        x = self.conv1(x)  # (batch_size, 32, 8000)
        x = self.relu1(x)
        x = self.pool1(x)  # (batch_size, 32, 4000)

        # 第二层卷积+激活+池化
        x = self.conv2(x)  # (batch_size, 64, 4000)
        x = self.relu2(x)
        x = self.pool2(x)  # (batch_size, 64, 2000)

        # 第三层卷积+激活+池化
        x = self.conv3(x)  # (batch_size, 128, 2000)
        x = self.relu3(x)
        x = self.pool3(x)  # (batch_size, 128, 1000)

        # 展平特征：(batch_size, 128*1000)
        x = x.flatten(1)

        # 全连接层
        x = self.fc1(x)  # (batch_size, 512)
        x = self.relu4(x)
        x = self.fc2(x)

        return x


class EnhancedTCN_mel(nn.Module):
    """增强版TCN：残差块+注意力机制"""

    def __init__(self, input_channels=1, num_classes=2, num_channels=[32, 64, 128],
                 kernel_size=3, dropout=0.4):
        super(EnhancedTCN_mel, self).__init__()

        # 预处理层
        self.pre_conv = nn.Conv2d(input_channels, 16, kernel_size=1)
        self.pre_bn = nn.BatchNorm2d(16)

        layers = []
        num_levels = len(num_channels)

        # 构建残差块
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_ch = 16 if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]

            layers.append(
                ResidualTemporalBlock(
                    in_ch, out_ch, kernel_size,
                    stride=1, dilation=dilation_size,
                    padding=(kernel_size - 1) * dilation_size // 2,
                    dropout=dropout
                )
            )

        self.tcn_layers = nn.Sequential(*layers)

        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_channels[-1], num_channels[-1] // 16, 1),
            nn.ReLU(),
            nn.Conv2d(num_channels[-1] // 16, num_channels[-1], 1),
            nn.Sigmoid()
        )

        # 分类头
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc_layers = nn.Sequential(
            nn.Linear(num_channels[-1], 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # 预处理
        x = F.relu(self.pre_bn(self.pre_conv(x)))

        # TCN特征提取
        features = self.tcn_layers(x)

        # 通道注意力
        ca_weights = self.channel_attention(features)
        features = features * ca_weights

        # 分类
        out = self.avg_pool(features)
        out = out.view(out.size(0), -1)
        out = self.fc_layers(out)

        return out


# 增强版时间块：添加BN、残差、DropBlock
class TemporalBlock_wav(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super(TemporalBlock_wav, self).__init__()
        padding = (kernel_size - 1) * dilation // 2  # 保持序列长度不变

        # 第一层卷积 + 层归一化（比BN更适合序列数据）
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)  # 适配输入序列长度
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # 第二层卷积 + 层归一化
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # DropBlock：比Dropout更适合卷积层的正则化
        self.dropblock = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        # 残差连接：处理通道数不匹配的情况
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)  # 层归一化：先归一化再激活，效果更好
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        # DropBlock：对空间维度（序列维度）进行正则化
        out = out.unsqueeze(2)  # (B, C, 25, L) → 适配2D Dropout
        out = self.dropblock(out)
        out = out.squeeze(2)

        # 残差连接
        if self.downsample is not None:
            residual = self.downsample(residual)
        out += residual
        out = self.relu(out)
        return out


# 通道注意力模块：强化重要通道的特征
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


# 修复后的时间注意力模块：正确处理维度
class TemporalAttention(nn.Module):
    def __init__(self, channels, seq_len):
        super(TemporalAttention, self).__init__()
        self.channels = channels
        self.seq_len = seq_len
        # 修正：输入维度是通道数channels，不是序列长度seq_len
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.Tanh(),
            nn.Linear(channels // 2, 1),  # 输出单个注意力权重
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        # x: (B, C, L) → (B, L, C) → 计算每个时间步的注意力权重
        x_perm = x.permute(0, 2, 1)  # (32, 8000, 256)
        attn_weights = self.fc(x_perm)  # (32, 8000, 25)
        # 应用注意力权重：(32, 8000, 256) * (32, 8000, 25) = (32, 8000, 256)
        x_attn = x_perm * attn_weights
        # 转换回原维度：(32, 256, 8000)
        return x_attn.permute(0, 2, 1)


class TCN_wav(nn.Module):
    """
    增强版TCN网络，修复维度错误，添加注意力、残差、归一化、DropBlock等模块提升准确性
    输入：(batch_size, 8000) → 音频波形数据
    输出：(batch_size, num_classes) → 默认2（SBP/DBP）
    """

    def __init__(self, out_put=2, input_channels=1, num_channels=[32, 64, 128, 256, 256], kernel_size=3,
                 dropout=0.2):
        super(TCN_wav, self).__init__()
        self.num_classes = out_put
        self.input_channels = input_channels
        self.num_channels = num_channels
        self.kernel_size = kernel_size

        # 25. 输入预处理：添加卷积+BN，增强初始特征提取
        self.input_proj = nn.Sequential(
            nn.Conv1d(input_channels, input_channels * 8, 7, padding=3, stride=1),
            nn.BatchNorm1d(input_channels * 8),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 3. 构建增强版TCN层（带残差、LN、DropBlock）
        layers = []
        num_levels = len(num_channels)
        # 调整输入通道数（匹配input_proj的输出）
        adjusted_input = input_channels * 8
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = adjusted_input if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [
                TemporalBlock_wav(in_channels, out_channels, kernel_size, dilation=dilation_size, dropout=dropout)
            ]
        self.tcn_layers = nn.Sequential(*layers)

        # 15. 注意力模块：通道+时间双注意力（修复时间注意力的初始化参数）
        self.channel_attn = ChannelAttention(num_channels[-1])
        self.temporal_attn = TemporalAttention(num_channels[-1], 8000)  # 传入通道数和序列长度

        # 4. 改进的池化层：平均池化+最大池化融合
        self.avg_pool = nn.AdaptiveAvgPool1d(32)  # 参数爆炸
        self.max_pool = nn.AdaptiveMaxPool1d(32)  # 参数爆炸

        # 5. 增强版全连接层：添加批归一化、Dropout、L2正则化
        self.fc1 = nn.Linear(num_channels[-1] * 32 * 2, 512)  # *3 因为融合了两种池化特征
        self.bn1 = nn.BatchNorm1d(512)
        self.relu = nn.ReLU()
        self.dropout_fc = nn.Dropout(0.5)  # 全连接层dropout更大

        # 分类头：添加瓶颈层+dropout，防止过拟合
        self.fc_bottleneck = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, out_put)

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 输入x形状：(batch_size, 8000) → 扩展通道维度为(batch_size, 25, 8000)
        x = x.unsqueeze(1)

        # 输入预处理：增强初始特征
        x = self.input_proj(x)

        # TCN层前向传播：输出形状 (batch_size, 256, 8000)
        x = self.tcn_layers(x)

        # 注意力机制：先通道注意力，再时间注意力
        x = self.channel_attn(x)
        x = self.temporal_attn(x)

        # 特征融合：平均池化 + 最大池化
        x_avg = self.avg_pool(x)
        x_max = self.max_pool(x)
        x = torch.cat([x_avg, x_max], dim=1)  # (B, 256*3, 1000)

        # 展平特征：(batch_size, 256*3*1000)
        x = x.flatten(1)

        # 全连接层：带BN和Dropout
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout_fc(x)

        # 瓶颈层：进一步压缩特征，防止过拟合
        x = self.fc_bottleneck(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout_fc(x)

        x = self.fc2(x)

        return x


# 修复后的残差块：支持元组形式的kernel_size和stride
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(ResidualBlock, self).__init__()

        # 处理元组/标量输入，统一转为元组格式
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)

        # 计算padding（分别对高度和宽度维度计算）
        padding = ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)

        # 主卷积路径
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, (1, 1), padding)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 残差连接（处理通道数/尺寸不匹配）
        self.downsample = None
        # 只要stride不是(25,25) 或 通道数不匹配，就需要下采样
        if stride != (1, 1) or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(residual)

        out += residual
        out = self.relu(out)
        return out


class CNN_mel(nn.Module):
    def __init__(self, out_put=2, dropout_rate=0.2):
        """
        处理mel频谱图的CNN模型（适配输入：[batch_size, 25, 128, 16]）
        Args:
            out_put: 分类数量（默认2分类，可根据任务调整）
            dropout_rate: dropout正则化率
        输入：(batch_size, 25, 128, 16) → 已包含通道维度
        输出：(batch_size, num_classes)
        """
        super(CNN_mel, self).__init__()

        # 25. 初始卷积层（直接处理带通道的输入）
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # (32,25,128,16) → (32,32,64,8)
        )

        # 3. 残差卷积块（核心特征提取，适配128×16的mel图尺寸）
        self.res_block1 = ResidualBlock(32, 64, kernel_size=(3, 3), stride=(2, 1))  # (32,32,64,8) → (32,64,32,8)
        self.res_block2 = ResidualBlock(64, 128, kernel_size=(3, 3), stride=(2, 2))  # (32,64,32,8) → (32,128,16,4)
        self.res_block3 = ResidualBlock(128, 256, kernel_size=(3, 3), stride=(2, 1))  # (32,128,16,4) → (32,256,8,4)

        # 15. 全局池化（融合空间特征，减少参数量）
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))  # (32,256,8,4) → (32,256,25,25)
        self.global_max_pool = nn.AdaptiveMaxPool2d((1, 1))  # 融合最大池化特征

        # 4. 分类头（带dropout防止过拟合）
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256 * 2, 128),  # *3 因为融合了avg和max池化特征
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_put)
        )

    def forward(self, x):
        """
        前向传播（适配输入：(batch_size, 25, 128, 16)）
        Args:
            x: 输入张量，形状为(batch_size, 25, 128, 16)
        Returns:
            分类输出，形状为(batch_size, num_classes)
        """
        # 无需扩展通道维度（输入已包含channel=25）
        # 特征提取
        x = self.stem(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)

        # 特征融合：平均池化 + 最大池化
        x_avg = self.global_avg_pool(x)
        x_max = self.global_max_pool(x)
        x = torch.cat([x_avg, x_max], dim=1)  # (32, 512, 25, 25)

        # 分类
        out = self.classifier(x)

        return out


class FrequencyAttention(nn.Module):
    """频率维度注意力模块（沿频率轴计算注意力权重）"""

    def __init__(self, in_channels, reduction=16):
        super(FrequencyAttention, self).__init__()
        # 沿频率轴进行全局平均池化和最大池化
        self.avg_pool = nn.AdaptiveAvgPool2d((None, 1))  # 输出形状: (B, C, T, 25)
        self.max_pool = nn.AdaptiveMaxPool2d((None, 1))  # 输出形状: (B, C, T, 25)

        # 共享的MLP用于生成注意力权重
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, T, F)
        avg_out = self.avg_pool(x)  # (B, C, T, 25)
        max_out = self.max_pool(x)  # (B, C, T, 25)

        avg_weight = self.shared_mlp(avg_out)  # (B, C, T, 25)
        max_weight = self.shared_mlp(max_out)  # (B, C, T, 25)

        weight = self.sigmoid(avg_weight + max_weight)  # (B, C, T, 25)
        return x * weight


# ============================================================
# 3. 时间维度注意力模块
# ============================================================
class TemporalAttention_TFA(nn.Module):
    """时间维度注意力模块（沿时间轴计算注意力权重）"""

    def __init__(self, in_channels, reduction=16):
        super(TemporalAttention_TFA, self).__init__()
        # 沿时间轴进行全局平均池化和最大池化
        self.avg_pool = nn.AdaptiveAvgPool2d((1, None))  # 输出形状: (B, C, 25, F)
        self.max_pool = nn.AdaptiveMaxPool2d((1, None))  # 输出形状: (B, C, 25, F)

        # 共享的MLP用于生成注意力权重
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, T, F)
        avg_out = self.avg_pool(x)  # (B, C, 25, F)
        max_out = self.max_pool(x)  # (B, C, 25, F)

        avg_weight = self.shared_mlp(avg_out)  # (B, C, 25, F)
        max_weight = self.shared_mlp(max_out)  # (B, C, 25, F)

        weight = self.sigmoid(avg_weight + max_weight)  # (B, C, 25, F)
        return x * weight


# ============================================================
# 15. 增强残差块（带通道注意力）
# ============================================================
class SEBlock(nn.Module):
    """Squeeze-and-Excitation通道注意力模块"""

    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * weight


class EnhancedResidualBlock(nn.Module):
    """增强残差块（卷积 + BatchNorm + SE注意力 + 残差连接）"""

    def __init__(self, in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1)):
        super(EnhancedResidualBlock, self).__init__()

        padding = (kernel_size[0] // 2, kernel_size[1] // 2)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # 跳跃连接：如果尺寸或通道数变化，使用1x1卷积调整
        self.shortcut = nn.Sequential()
        if stride != (1, 1) or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.se(x)
        x = self.relu(x + residual)
        return x


# ============================================================
# 4. 完整TFANet模型
# ============================================================
class TFANet(nn.Module):
    """
    Time-Frequency Attention Network for Mel Spectrogram

    输入形状: (batch_size, 25, 128, 16)
        - 25: 单通道（Mel谱图灰度图）
        - 128: 时间帧数
        - 16: Mel频带数

    输出形状: (batch_size, num_classes) 用于分类任务
             或 (batch_size, 25) 用于回归任务
    """

    def __init__(self, out_put=2, dropout_rate=0.3):
        super(TFANet, self).__init__()

        # 输入形状: (B, 25, 128, 16)

        # 阶段1: 初始卷积 + 时间注意力 + 频率注意力
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # (B, 32, 64, 8)
        )

        # 时间注意力 + 频率注意力模块
        self.temporal_attn1 = TemporalAttention_TFA(32)
        self.freq_attn1 = FrequencyAttention(32)

        # 阶段2: 残差块1（下采样时间维度）
        self.res_block1 = EnhancedResidualBlock(32, 64, kernel_size=(3, 3), stride=(2, 1))
        # 输出: (B, 64, 32, 8)

        self.temporal_attn2 = TemporalAttention_TFA(64)
        self.freq_attn2 = FrequencyAttention(64)

        # 阶段3: 残差块2（下采样时间和频率维度）
        self.res_block2 = EnhancedResidualBlock(64, 128, kernel_size=(3, 3), stride=(2, 2))
        # 输出: (B, 128, 16, 4)

        self.temporal_attn3 = TemporalAttention_TFA(128)
        self.freq_attn3 = FrequencyAttention(128)

        # 阶段4: 残差块3（下采样时间维度）
        self.res_block3 = EnhancedResidualBlock(128, 256, kernel_size=(3, 3), stride=(2, 1))
        # 输出: (B, 256, 8, 4)

        # 全局池化层
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # 分类/回归头
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256 * 2, 128),  # *3 因为融合avg和max池化
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_put)
        )

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入张量，形状 (batch_size, 25, 128, 16)
        Returns:
            输出张量，形状 (batch_size, num_classes)
        """
        # 初始卷积
        x = self.stem(x)  # (B, 32, 64, 8)

        # 时间+频率注意力
        x = self.temporal_attn1(x)
        x = self.freq_attn1(x)

        # 残差块1 + 注意力
        x = self.res_block1(x)  # (B, 64, 32, 8)
        x = self.temporal_attn2(x)
        x = self.freq_attn2(x)

        # 残差块2 + 注意力
        x = self.res_block2(x)  # (B, 128, 16, 4)
        x = self.temporal_attn3(x)
        x = self.freq_attn3(x)

        # 残差块3
        x = self.res_block3(x)  # (B, 256, 8, 4)

        # 全局池化融合
        x_avg = self.global_avg_pool(x)  # (B, 256, 25, 25)
        x_max = self.global_max_pool(x)  # (B, 256, 25, 25)
        x = torch.cat([x_avg, x_max], dim=1)  # (B, 512, 25, 25)

        # 分类
        x = x.flatten(1)  # (B, 512)
        out = self.classifier(x)  # (B, num_classes)

        return out


class fusion_PCG_CoAttn(nn.Module):
    def __init__(self, out_put=16, dropout_rate=0.2):
        super(fusion_PCG_CoAttn, self).__init__()
        self.audio_mel_model = TFANet(out_put=512)
        self.audio_wav_model = TCN_wav(out_put=512)

        self.co_attention = nn.MultiheadAttention(embed_dim=512, num_heads=8)

        self.mel_proj = nn.Linear(512, 512)
        self.wav_proj = nn.Linear(512, 512)

        self.fusion = nn.Sequential(
            nn.Linear(512 * 2, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_put)
        )

    def forward(self, audio_mel, audio_wav):
        # 提取特征
        mel_feat = self.audio_mel_model(audio_mel)  # (batch, 512)
        wav_feat = self.audio_wav_model(audio_wav)  # (batch, 512)

        # 投影到共享空间
        mel_proj = self.mel_proj(mel_feat)  # (batch, 512)
        wav_proj = self.wav_proj(wav_feat)  # (batch, 512)

        mel_seq = mel_proj.unsqueeze(0)  # (25, batch, 512)
        wav_seq = wav_proj.unsqueeze(0)  # (25, batch, 512)

        # 拼接成 (3, batch, 512)
        joint_features = torch.cat([mel_seq, wav_seq], dim=0)  # (3, batch, 512)

        # 自注意力
        attended, _ = self.co_attention(joint_features, joint_features, joint_features)

        # 分离两个模态的注意力输出
        mel_attended = attended[0, :, :]  # (batch, 512)
        wav_attended = attended[1, :, :]  # (batch, 512)

        # 融合
        fused = self.fusion(torch.cat([mel_attended, wav_attended], dim=1))  # (batch, 512)

        output = self.classifier(fused)
        return output


class MultimodalBPModel(nn.Module):
    def __init__(self, fused_dim=32, manual_dim=78, projection_dim=64, num_heads=4):
        super().__init__()
        self.fusion_wav_mel = fusion_PCG_CoAttn(out_put=fused_dim, dropout_rate=0.2)
        self.fusion_manual = ContrastiveAttentionBPModel(
            fused_dim=fused_dim,
            manual_dim=manual_dim,
            projection_dim=projection_dim,
            num_heads=num_heads
        )

    def forward(self, Mel, Wav, Manual, return_loss=True):
        fused_features = self.fusion_wav_mel(Mel, Wav)
        bp, contrastive_loss = self.fusion_manual(fused_features, Manual, return_loss=True)
        if return_loss:
            return bp, contrastive_loss
        return bp


class MultimodalBPModel(nn.Module):
    def __init__(self, fused_dim=32, manual_dim=78, projection_dim=64, num_heads=4):
        super().__init__()
        self.fusion_wav_mel = fusion_PCG_CoAttn(out_put=fused_dim, dropout_rate=0.2)
        self.fusion_manual = ContrastiveAttentionBPModel(
            fused_dim=fused_dim,
            manual_dim=manual_dim,
            projection_dim=projection_dim,
            num_heads=num_heads
        )

    def forward(self, Mel, Wav, Manual, return_loss=True):
        fused_features = self.fusion_wav_mel(Mel, Wav)
        bp, contrastive_loss = self.fusion_manual(fused_features, Manual, return_loss=True)
        if return_loss:
            return bp.float(), contrastive_loss.float()
        return bp.float()


if __name__ == "__main__":
    # 初始化模型（默认2分类）
    model = CNN_mel(out_put=2)
    # print(model)

    # 生成模拟输入：batch_size=32, channel=25, mel_bands=128, time_steps=16
    batch_input = torch.randn(32, 1, 128, 16)
    print(f"输入形状：{batch_input.shape}")

    # 前向传播
    output = model(batch_input)
    print(f"输出形状：{output.shape}")  # 应输出 (32, 3)

    # 验证维度流转
    print("\n维度流转过程：")
    x = batch_input
    print(f"初始输入: {x.shape}")
    x = model.stem(x)
    print(f"Stem层后: {x.shape}")
    x = model.res_block1(x)
    print(f"ResBlock1后: {x.shape}")
    x = model.res_block2(x)
    print(f"ResBlock2后: {x.shape}")
    x = model.res_block3(x)
    print(f"ResBlock3后: {x.shape}")

    model1 = fusion_PCG_CoAttn()
    print(model1)
    batch_input_wav = torch.randn(32, 8000)
    batch_input_mel = torch.randn(32, 1, 128, 16)
    output = model1(batch_input_mel, batch_input_wav)
    print(output.shape)
