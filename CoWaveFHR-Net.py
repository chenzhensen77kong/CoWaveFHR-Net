import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt


# =========================
# Basic Blocks
# =========================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, k=31):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        pad = k // 2
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, out_channels, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# =========================
# Wavelet Blocks
# =========================
class DWT_1D(nn.Module):
    def __init__(self, wavelet):
        super().__init__()
        self.wavelet = wavelet
        coeffs = pywt.Wavelet(self.wavelet).filter_bank
        self.dec_lo = torch.Tensor(coeffs[0]).view(1, 1, -1)
        self.dec_hi = torch.Tensor(coeffs[1]).view(1, 1, -1)
        self.register_buffer("dec_lo_filt", self.dec_lo)
        self.register_buffer("dec_hi_filt", self.dec_hi)
        self.filter_len = len(coeffs[0])

    def forward(self, x):
        pad = self.filter_len // 2 - 1
        approx = F.conv1d(
            x,
            self.dec_lo_filt.repeat(x.size(1), 1, 1),
            stride=2,
            padding=pad,
            groups=x.size(1)
        )
        detail = F.conv1d(
            x,
            self.dec_hi_filt.repeat(x.size(1), 1, 1),
            stride=2,
            padding=pad,
            groups=x.size(1)
        )
        return approx, detail


class IDWT_1D(nn.Module):
    def __init__(self, wavelet):
        super().__init__()
        coeffs = pywt.Wavelet(wavelet).filter_bank
        self.rec_lo = torch.Tensor(coeffs[2]).view(1, 1, -1)
        self.rec_hi = torch.Tensor(coeffs[3]).view(1, 1, -1)
        self.register_buffer("rec_lo_filt", self.rec_lo)
        self.register_buffer("rec_hi_filt", self.rec_hi)

    def forward(self, approx, detail):
        pad = (self.rec_lo_filt.size(-1) - 1) // 2
        x_lo = F.conv_transpose1d(
            approx,
            self.rec_lo_filt.repeat(approx.size(1), 1, 1),
            stride=2,
            padding=pad,
            groups=approx.size(1)
        )
        x_hi = F.conv_transpose1d(
            detail,
            self.rec_hi_filt.repeat(detail.size(1), 1, 1),
            stride=2,
            padding=pad,
            groups=detail.size(1)
        )
        return x_lo + x_hi


# =========================
# Attention / Interaction
# =========================
class ChannelAttentionModule(nn.Module):
    def __init__(self, channel, ratio=16):
        super().__init__()
        hidden = max(channel // ratio, 4)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv1d(channel, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = self.shared_mlp(self.avg_pool(x))
        maxout = self.shared_mlp(self.max_pool(x))
        return self.sigmoid(avgout + maxout)


class SpatialAttentionModule(nn.Module):
    def __init__(self, k=31):
        super().__init__()
        pad = k // 2
        self.conv = nn.Conv1d(2, 1, kernel_size=k, padding=pad)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.channel_attention = ChannelAttentionModule(channel)
        self.spatial_attention = SpatialAttentionModule()

    def forward(self, x):
        x = self.channel_attention(x) * x
        x = self.spatial_attention(x) * x
        return x


class Interaction_Block(nn.Module):
    """
    原始版本：approx -> guide detail
    这里保留，作为 encoder 内部的 baseline-aware detail refinement
    """
    def __init__(self, in_channel, out_channel, k=31):
        super().__init__()
        pad = k // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_channel * 2, in_channel * 2, kernel_size=k, padding=pad),
            nn.BatchNorm1d(in_channel * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv1d(in_channel * 2, in_channel * 2, kernel_size=k, padding=pad),
            nn.BatchNorm1d(in_channel * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv1d(in_channel * 2, out_channel, kernel_size=k, padding=pad),
            nn.Sigmoid()
        )

    def forward(self, x_approx, x_detail):
        x_cat = torch.cat([x_approx, x_detail], dim=1)
        x_mask = self.conv(x_cat)
        h_detail = x_detail * x_mask + x_detail
        return h_detail


# =========================
# Transformer Bottleneck
# =========================
class ViTLayer1D(nn.Module):
    def __init__(self, dim=1024, num_heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: [B, C, L] -> [L, B, C]
        x = x.permute(2, 0, 1)
        residual = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = residual + x

        # [L, B, C] -> [B, C, L]
        x = x.permute(1, 2, 0)
        return x


# =========================
# Encoder / Decoder Units
# =========================
class SharedWaveletDown(nn.Module):
    """
    返回：
    - next_x: 下一层输入（由 approx 经 conv 得到）
    - approx: 原始低频
    - detail_refined: 细化后的高频
    """
    def __init__(self, in_channels, out_channels, wavelet):
        super().__init__()
        self.dwt = DWT_1D(wavelet)
        self.interaction = Interaction_Block(in_channels, in_channels)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        approx, detail = self.dwt(x)
        detail_refined = self.interaction(approx, detail)
        next_x = self.conv(approx)
        return next_x, approx, detail_refined


class BaselineUp(nn.Module):
    """
    baseline decoder 更偏向低频恢复
    """
    def __init__(self, in_channels, out_channels, wavelet):
        super().__init__()
        self.reduce = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.idwt = IDWT_1D(wavelet)
        self.conv = DoubleConv(out_channels, out_channels)

    def forward(self, x_down, approx_skip):
        x_down = self.reduce(x_down)
        x = self.idwt(x_down, approx_skip)
        x = self.conv(x)
        return x


class EventUp(nn.Module):
    """
    event decoder 更偏向高频恢复
    """
    def __init__(self, in_channels, out_channels, wavelet):
        super().__init__()
        self.reduce = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.idwt = IDWT_1D(wavelet)
        self.conv = DoubleConv(out_channels, out_channels)

    def forward(self, x_down, detail_skip):
        x_down = self.reduce(x_down)
        x = self.idwt(x_down, detail_skip)
        x = self.conv(x)
        return x


# =========================
# Prompt Encoders
# =========================
class PromptEncoder1D(nn.Module):
    """
    将粗预测 + 特征编码为 prompt
    """
    def __init__(self, in_channels, prompt_channels, k=15):
        super().__init__()
        pad = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, prompt_channels, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm1d(prompt_channels),
            nn.GELU(),
            nn.Conv1d(prompt_channels, prompt_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(prompt_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


# =========================
# Mutual Prompt Interaction
# =========================
class MutualPromptInteraction1D(nn.Module):
    """
    baseline feature <-> event feature 双向提示交互
    """
    def __init__(self, feat_ch, prompt_ch, k=15):
        super().__init__()
        pad = k // 2

        self.baseline_gate = nn.Sequential(
            nn.Conv1d(feat_ch + prompt_ch, feat_ch, kernel_size=1),
            nn.Sigmoid()
        )
        self.event_gate = nn.Sequential(
            nn.Conv1d(feat_ch + prompt_ch, feat_ch, kernel_size=1),
            nn.Sigmoid()
        )

        self.baseline_refine = nn.Sequential(
            nn.Conv1d(feat_ch, feat_ch, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm1d(feat_ch),
            nn.GELU()
        )
        self.event_refine = nn.Sequential(
            nn.Conv1d(feat_ch, feat_ch, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm1d(feat_ch),
            nn.GELU()
        )

    def forward(self, feat_b, feat_e, prompt_b, prompt_e):
        # baseline branch uses event prompt
        gate_b = self.baseline_gate(torch.cat([feat_b, prompt_e], dim=1))
        feat_b = feat_b * gate_b + feat_b
        feat_b = self.baseline_refine(feat_b)

        # event branch uses baseline prompt
        gate_e = self.event_gate(torch.cat([feat_e, prompt_b], dim=1))
        feat_e = feat_e * gate_e + feat_e
        feat_e = self.event_refine(feat_e)

        return feat_b, feat_e


# =========================
# Optional Helpers
# =========================
class ResidualCueEncoder(nn.Module):
    """
    编码 residual cue: x - baseline
    """
    def __init__(self, in_channels=1, out_channels=64, k=15):
        super().__init__()
        pad = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


# =========================
# Main Model
# =========================
class CoWaveFHRNet(nn.Module):
    """
    Outputs:
        {
            "baseline_coarse": [B, 1, L],
            "baseline_refined": [B, 1, L],
            "event_coarse": [B, 3, L],
            "event_refined": [B, 3, L]
        }
    """
    def __init__(self, n_channels=1, event_classes=3, wavelet="db4", base_ch=64):
        super().__init__()
        self.n_channels = n_channels
        self.event_classes = event_classes
        self.base_ch = base_ch

        # -------- shared encoder --------
        self.inc = DoubleConv(n_channels, base_ch)
        self.down1 = SharedWaveletDown(base_ch, base_ch * 2, wavelet)
        self.down2 = SharedWaveletDown(base_ch * 2, base_ch * 4, wavelet)
        self.down3 = SharedWaveletDown(base_ch * 4, base_ch * 8, wavelet)
        self.down4 = SharedWaveletDown(base_ch * 8, base_ch * 16, wavelet)

        self.cbam_a1 = CBAM(base_ch)
        self.cbam_a2 = CBAM(base_ch * 2)
        self.cbam_a3 = CBAM(base_ch * 4)
        self.cbam_a4 = CBAM(base_ch * 8)

        self.cbam_d1 = CBAM(base_ch)
        self.cbam_d2 = CBAM(base_ch * 2)
        self.cbam_d3 = CBAM(base_ch * 4)
        self.cbam_d4 = CBAM(base_ch * 8)

        self.vit = ViTLayer1D(dim=base_ch * 16)

        # -------- coarse baseline decoder --------
        self.base_up1_c = BaselineUp(base_ch * 16, base_ch * 8, wavelet)
        self.base_up2_c = BaselineUp(base_ch * 8, base_ch * 4, wavelet)
        self.base_up3_c = BaselineUp(base_ch * 4, base_ch * 2, wavelet)
        self.base_up4_c = BaselineUp(base_ch * 2, base_ch, wavelet)
        self.base_head_coarse = OutConv(base_ch, 1)

        # -------- coarse event decoder --------
        self.event_up1_c = EventUp(base_ch * 16, base_ch * 8, wavelet)
        self.event_up2_c = EventUp(base_ch * 8, base_ch * 4, wavelet)
        self.event_up3_c = EventUp(base_ch * 4, base_ch * 2, wavelet)
        self.event_up4_c = EventUp(base_ch * 2, base_ch, wavelet)
        self.event_head_coarse = OutConv(base_ch, event_classes)

        # -------- prompt encoders --------
        # baseline prompt from baseline_coarse + low-frequency feature
        self.base_prompt_encoder = PromptEncoder1D(
            in_channels=1 + base_ch,
            prompt_channels=base_ch
        )

        # event prompt from event_coarse prob + high-frequency feature
        self.event_prompt_encoder = PromptEncoder1D(
            in_channels=event_classes + base_ch,
            prompt_channels=base_ch
        )

        # residual cue for event refinement
        self.residual_encoder = ResidualCueEncoder(in_channels=1, out_channels=base_ch)

        # -------- mutual prompt interaction at top-level refine stage --------
        self.mutual_top = MutualPromptInteraction1D(
            feat_ch=base_ch,
            prompt_ch=base_ch
        )

        # -------- refine decoders --------
        self.base_refine_fuse = DoubleConv(base_ch * 2, base_ch)
        self.event_refine_fuse = DoubleConv(base_ch * 3, base_ch)

        self.base_head_refine = OutConv(base_ch, 1)
        self.event_head_refine = OutConv(base_ch, event_classes)

    def forward(self, x):
        # =========================
        # Shared Encoder
        # =========================
        x0 = self.inc(x)  # [B, 64, L]

        x1, a1, d1 = self.down1(x0)
        x2, a2, d2 = self.down2(x1)
        x3, a3, d3 = self.down3(x2)
        x4, a4, d4 = self.down4(x3)

        a1 = self.cbam_a1(a1)
        a2 = self.cbam_a2(a2)
        a3 = self.cbam_a3(a3)
        a4 = self.cbam_a4(a4)

        d1 = self.cbam_d1(d1)
        d2 = self.cbam_d2(d2)
        d3 = self.cbam_d3(d3)
        d4 = self.cbam_d4(d4)

        bottleneck = self.vit(x4)

        # =========================
        # Stage 1: Coarse Baseline Decoder
        # =========================
        b = self.base_up1_c(bottleneck, a4)
        b = self.base_up2_c(b, a3)
        b = self.base_up3_c(b, a2)
        b = self.base_up4_c(b, a1)
        baseline_coarse = self.base_head_coarse(b)

        # =========================
        # Stage 1: Coarse Event Decoder
        # =========================
        e = self.event_up1_c(bottleneck, d4)
        e = self.event_up2_c(e, d3)
        e = self.event_up3_c(e, d2)
        e = self.event_up4_c(e, d1)
        event_coarse = self.event_head_coarse(e)

        # =========================
        # Prompt Construction
        # top-level low/high features are b and e
        # =========================
        event_prob = torch.softmax(event_coarse, dim=1)

        base_prompt_in = torch.cat([baseline_coarse, b], dim=1)
        event_prompt_in = torch.cat([event_prob, e], dim=1)

        prompt_b = self.base_prompt_encoder(base_prompt_in)
        prompt_e = self.event_prompt_encoder(event_prompt_in)

        # =========================
        # Residual cue for event branch
        # event decision should reference x - baseline
        # =========================
        residual = x - baseline_coarse
        residual_feat = self.residual_encoder(residual)

        # =========================
        # Mutual Prompt Refinement
        # =========================
        feat_b, feat_e = self.mutual_top(
            feat_b=b,
            feat_e=e,
            prompt_b=prompt_b,
            prompt_e=prompt_e
        )

        # baseline refine: feature + event prompt suppression cue
        feat_b = self.base_refine_fuse(torch.cat([feat_b, prompt_e], dim=1))
        baseline_refined = self.base_head_refine(feat_b)

        # refined residual cue
        residual_refined = x - baseline_refined
        residual_feat_refined = self.residual_encoder(residual_refined)

        # event refine: feature + baseline prompt + residual cue
        feat_e = self.event_refine_fuse(torch.cat([feat_e, prompt_b, residual_feat_refined], dim=1))
        event_refined = self.event_head_refine(feat_e)

        return {
            "baseline_coarse": baseline_coarse,
            "baseline_refined": baseline_refined,
            "event_coarse": event_coarse,
            "event_refined": event_refined
        }


# =========================
# Quick Test
# =========================
if __name__ == "__main__":
    model = CoWaveFHRNet(
        n_channels=1,
        event_classes=3,
        wavelet="db4",
        base_ch=64
    )
    x = torch.randn(2, 1, 2400)  # example: 20-min FHR segment
    y = model(x)

    for k, v in y.items():
        print(k, v.shape)