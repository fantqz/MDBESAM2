import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialReductionAttention(nn.Module):
    def __init__(self, dim, num_heads=1, qk_scale=None, attn_drop=0, sr_ratio=1):
        super().__init__()
        assert (
            dim % num_heads == 0
        ), f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** (-0.5)
        self.sr_ratio = sr_ratio
        self.q = nn.Conv2d(dim, dim, kernel_size=1)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.attn_drop = nn.Dropout(attn_drop)
        if sr_ratio > 1:
            self.sr = nn.Sequential(
                nn.Conv2d(
                    dim,
                    dim,
                    kernel_size=sr_ratio + 3,
                    stride=sr_ratio,
                    padding=(sr_ratio + 3) // 2,
                    groups=dim,
                ),
                nn.BatchNorm2d(dim),
                nn.GELU(),
            )
            self.norm = nn.LayerNorm(dim)
            self.act = nn.GELU()
        else:
            self.sr = nn.Identity()
            self.norm = None
            self.act = None
        self.local_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x)
        q = q.reshape(B, self.num_heads, C // self.num_heads, H * W)
        if self.sr_ratio > 1:
            x_ = self.sr(x)
            x_ = self.local_conv(x_)
            if self.norm is not None:
                x_ = x_.reshape(B, C, -1).transpose(1, 2)
                x_ = self.norm(x_)
                x_ = self.act(x_)
                x_ = x_.transpose(1, 2).reshape(
                    B, C, H // self.sr_ratio, W // self.sr_ratio
                )
            k, v = torch.chunk(self.kv(x_), 2, dim=1)
        else:
            k, v = torch.chunk(self.kv(x), 2, dim=1)
        k = k.reshape(B, self.num_heads, C // self.num_heads, -1)
        v = v.reshape(B, self.num_heads, C // self.num_heads, -1)
        if self.sr_ratio > 1:
            q_hw = q.reshape(B * self.num_heads, C // self.num_heads, H, W)
            q_pooled = F.adaptive_avg_pool2d(
                q_hw, (H // self.sr_ratio, W // self.sr_ratio)
            )
            q = q_pooled.reshape(B, self.num_heads, C // self.num_heads, -1)
        attn = q @ k.transpose(-2, -1) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v
        if self.sr_ratio > 1:
            x = x.transpose(2, 3).reshape(B, C, H // self.sr_ratio, W // self.sr_ratio)
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        else:
            x = x.transpose(2, 3).reshape(B, C, H, W)
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch // 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 16, out_ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.conv(x)
        x = x * self.se(x)
        return x


class UpConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.up(x)
        return x


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    @property
    def W_l(self):
        return self.W_x

    def forward(self, g, x):
        F_local, U_global = x, g
        assert F_local.size(0) == U_global.size(0)
        assert F_local.shape[-2:] == U_global.shape[-2:]
        A_AG = self.psi(self.relu(self.W_l(F_local) + self.W_g(U_global)))
        F_l_hat = A_AG * F_local
        return F_l_hat


class AGLAF(nn.Module):
    def __init__(
        self, dim, reduction, sr_ratio, kernel_size=3, num_groups=2, num_heads=4
    ):
        super().__init__()
        assert dim % 2 == 0, f"dim {dim} should be divided by 2."
        dim_half = dim // 2
        self.local_mixer = nn.Sequential(
            nn.Conv2d(
                dim_half,
                dim_half,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=num_groups,
            ),
            nn.BatchNorm2d(dim_half),
            nn.GELU(),
        )
        self.global_mixer = SpatialReductionAttention(
            dim=dim_half, num_heads=num_heads, sr_ratio=sr_ratio
        )
        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.GroupNorm(1, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, 2, 1),
            nn.Softmax(dim=1),
        )
        self.project = nn.Sequential(
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.BatchNorm2d(dim // 4),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=1)
        local_feat = self.local_mixer(x1)
        global_feat = self.global_mixer(x2)
        temp_cat = torch.cat([local_feat, global_feat], dim=1)
        weights = self.weight_generator(temp_cat)
        local_weight = weights[:, 0:1, :, :]
        global_weight = weights[:, 1:2, :, :]
        fused_feat = local_weight * local_feat + global_weight * global_feat
        out = torch.cat([fused_feat, fused_feat], dim=1)
        out = self.project(out)
        return out


class AHAGSNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, width=32, reduction=8, sr=2):
        super().__init__()
        n1 = width
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_ch, filters[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(inplace=True),
        )
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Enc1 = nn.Sequential(
            ConvBlock(filters[0], filters[0]), AGLAF(filters[0], reduction, sr)
        )
        self.Enc2 = nn.Sequential(
            ConvBlock(filters[0], filters[1]), AGLAF(filters[1], reduction, sr)
        )
        self.Enc3 = nn.Sequential(
            ConvBlock(filters[1], filters[2]), AGLAF(filters[2], reduction, sr)
        )
        self.Enc4 = nn.Sequential(
            ConvBlock(filters[2], filters[3]), AGLAF(filters[3], reduction, sr)
        )
        self.Enc5 = nn.Sequential(
            ConvBlock(filters[3], filters[4]), AGLAF(filters[4], reduction, sr)
        )
        self.Up5 = UpConv(filters[4], filters[3])
        self.Att5 = AttentionGate(F_g=filters[3], F_l=filters[3], F_int=filters[2])
        self.Up_conv5 = ConvBlock(filters[4], filters[3])
        self.Up4 = UpConv(filters[3], filters[2])
        self.Att4 = AttentionGate(F_g=filters[2], F_l=filters[2], F_int=filters[1])
        self.Up_conv4 = ConvBlock(filters[3], filters[2])
        self.Up3 = UpConv(filters[2], filters[1])
        self.Att3 = AttentionGate(F_g=filters[1], F_l=filters[1], F_int=filters[0])
        self.Up_conv3 = ConvBlock(filters[2], filters[1])
        self.Up2 = UpConv(filters[1], filters[0])
        self.Att2 = AttentionGate(F_g=filters[0], F_l=filters[0], F_int=width)
        self.Up_conv2 = ConvBlock(filters[1], filters[0])
        self.Conv = nn.Conv2d(filters[0], out_ch, kernel_size=1)

    def forward(self, x):
        x = self.init_conv(x)
        e1 = self.Enc1(x)
        e2 = self.Enc2(self.Maxpool(e1))
        e3 = self.Enc3(self.Maxpool(e2))
        e4 = self.Enc4(self.Maxpool(e3))
        e5 = self.Enc5(self.Maxpool(e4))
        d5 = self.Up5(e5)
        e4 = self.Att5(g=d5, x=e4)
        d5 = self.Up_conv5(torch.cat([e4, d5], dim=1))
        d4 = self.Up4(d5)
        e3 = self.Att4(g=d4, x=e3)
        d4 = self.Up_conv4(torch.cat([e3, d4], dim=1))
        d3 = self.Up3(d4)
        e2 = self.Att3(g=d3, x=e2)
        d3 = self.Up_conv3(torch.cat([e2, d3], dim=1))
        d2 = self.Up2(d3)
        e1 = self.Att2(g=d2, x=e1)
        d2 = self.Up_conv2(torch.cat([e1, d2], dim=1))
        out = self.Conv(d2)
        return out
