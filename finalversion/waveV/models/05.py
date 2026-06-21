import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        padding = dilation
        self.conv1 = ConvBlock1D(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=padding,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        return self.act(out)


class DownsampleBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock1D(in_channels, out_channels, stride=2),
            ConvBlock1D(out_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class SqueezeExcite1D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.pool(x).squeeze(-1)
        weights = self.fc(weights).unsqueeze(-1)
        return x * weights


class AdaptivePeakPooling(nn.Module):
    def __init__(self, in_channels, hidden_dim=96):
        super().__init__()
        self.local_attention = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1),
        )
        self.global_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1),
        )
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x):
        local_scores = self.local_attention(x)
        global_scores = self.global_attention(x)
        weights = self.softmax(local_scores + global_scores)
        pooled = torch.sum(x * weights, dim=2)
        return pooled, weights


class ABRModel5(nn.Module):
    """
    Model 5:
    - 04 modelin bin + residual latency yapisini korur
    - inference'ta top-2 bin weighted latency kullanir
    - existence icin ayri no-wave guard ve calibration branch ekler
    - classification tarafini daha iyi kalibre etmeyi hedefler
    """

    def __init__(self, in_channels=1, latency_max=15.0, dropout=0.30):
        super().__init__()

        self.input_channels = in_channels
        self.latency_max = latency_max
        self.use_reference_pair = in_channels == 2
        self.num_bins = 6

        stem_in_channels = 3 if self.use_reference_pair else in_channels

        self.register_buffer("bin_lowers", torch.tensor([0.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32))
        self.register_buffer("bin_widths", torch.tensor([6.0, 1.0, 1.0, 1.0, 1.0, 5.0], dtype=torch.float32))

        self.stem = nn.Sequential(
            ConvBlock1D(stem_in_channels, 32, kernel_size=9, padding=4),
            ConvBlock1D(32, 32, kernel_size=5, padding=2),
        )
        self.layer1 = nn.Sequential(
            ResidualBlock1D(32),
            ResidualBlock1D(32),
        )
        self.layer2 = DownsampleBlock1D(32, 64)
        self.layer3 = nn.Sequential(
            ResidualBlock1D(64),
            ResidualBlock1D(64),
        )
        self.layer4 = DownsampleBlock1D(64, 128)
        self.layer5 = nn.Sequential(
            ResidualBlock1D(128),
            ResidualBlock1D(128, dilation=2),
            ResidualBlock1D(128, dilation=4),
            SqueezeExcite1D(128),
        )

        self.mid_proj = nn.Sequential(
            ConvBlock1D(64, 96, kernel_size=3, padding=1),
            ConvBlock1D(96, 96, kernel_size=3, padding=1),
        )
        self.local_branch = nn.Sequential(
            ConvBlock1D(32, 64, kernel_size=5, padding=2),
            ConvBlock1D(64, 64, kernel_size=5, padding=2),
            ConvBlock1D(64, 64, kernel_size=3, padding=1),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=8,
            dim_feedforward=256,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.peak_pool = AdaptivePeakPooling(128, hidden_dim=96)

        self.deep_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.deep_max_pool = nn.AdaptiveMaxPool1d(1)
        self.mid_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.mid_max_pool = nn.AdaptiveMaxPool1d(1)
        self.local_pool = nn.Sequential(
            nn.AvgPool1d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.early_pool = nn.AdaptiveAvgPool1d(1)

        fused_dim = 128 + 128 + 128 + 96 + 96 + 64 + 32

        self.shared_fusion = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 192),
            nn.GELU(),
        )

        self.intensity_embed = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, 16),
            nn.GELU(),
        )

        self.exist_aux_head = nn.Sequential(
            nn.Linear(192, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self.no_wave_guard_head = nn.Sequential(
            nn.Linear(192 + 16, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        self.latency_bin_head = nn.Sequential(
            nn.Linear(192 + 16, 160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 64),
            nn.GELU(),
            nn.Linear(64, self.num_bins),
        )

        self.latency_residual_head = nn.Sequential(
            nn.Linear(192 + 16, 160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 96),
            nn.GELU(),
            nn.Linear(96, self.num_bins),
        )

        self.calibration_head = nn.Sequential(
            nn.Linear(192 + 16 + 9, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, intensity=None):
        if self.use_reference_pair:
            reference = x[:, 0:1, :]
            current = x[:, 1:2, :]
            difference = torch.abs(current - reference)
            x = torch.cat([current, reference, difference], dim=1)

        if intensity is None:
            intensity = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        if intensity.dim() == 1:
            intensity = intensity.unsqueeze(-1)
        intensity_norm = intensity / 100.0

        x = self.stem(x)
        early_feat = self.layer1(x)
        mid_feat = self.layer3(self.layer2(early_feat))
        deep_feat = self.layer5(self.layer4(mid_feat))

        transformer_in = deep_feat.permute(0, 2, 1)
        transformer_out = self.transformer(transformer_in).permute(0, 2, 1)

        local_feat = self.local_pool(self.local_branch(early_feat)).squeeze(-1)
        mid_feat_proj = self.mid_proj(mid_feat)
        mid_avg_feat = self.mid_avg_pool(mid_feat_proj).squeeze(-1)
        mid_max_feat = self.mid_max_pool(mid_feat_proj).squeeze(-1)
        deep_avg_feat = self.deep_avg_pool(transformer_out).squeeze(-1)
        deep_max_feat = self.deep_max_pool(transformer_out).squeeze(-1)
        peak_feat, peak_weights = self.peak_pool(transformer_out)
        early_feat_pooled = self.early_pool(early_feat).squeeze(-1)

        fused_feat = torch.cat(
            [
                deep_avg_feat,
                deep_max_feat,
                peak_feat,
                mid_avg_feat,
                mid_max_feat,
                local_feat,
                early_feat_pooled,
            ],
            dim=1,
        )
        shared_feat = self.shared_fusion(fused_feat)
        intensity_feat = self.intensity_embed(intensity_norm)
        shared_with_intensity = torch.cat([shared_feat, intensity_feat], dim=1)

        exist_aux_logit = self.exist_aux_head(shared_feat).squeeze(-1)
        no_wave_guard_logit = self.no_wave_guard_head(shared_with_intensity).squeeze(-1)

        bin_logits = self.latency_bin_head(shared_with_intensity)
        bin_probs = torch.softmax(bin_logits, dim=1)

        residual_logits = self.latency_residual_head(shared_with_intensity)
        residual_frac = torch.sigmoid(residual_logits)
        residual_ms = residual_frac * self.bin_widths.unsqueeze(0)
        bin_latencies = self.bin_lowers.unsqueeze(0) + residual_ms

        latency_soft = (bin_probs * bin_latencies).sum(dim=1)

        top2_probs, top2_idx = torch.topk(bin_probs, k=2, dim=1)
        top2_latencies = torch.gather(bin_latencies, 1, top2_idx)
        top2_probs_norm = top2_probs / top2_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
        latency_top2 = (top2_probs_norm * top2_latencies).sum(dim=1)

        pred_bin_idx = torch.argmax(bin_logits, dim=1)
        top1_prob = top2_probs[:, 0]
        top2_prob = top2_probs[:, 1]
        bin_margin = top1_prob - top2_prob
        entropy = -(bin_probs * torch.log(bin_probs.clamp_min(1e-8))).sum(dim=1)

        calibration_features = torch.cat(
            [
                shared_feat,
                intensity_feat,
                top2_probs,
                top2_latencies / self.latency_max,
                latency_soft.unsqueeze(-1) / self.latency_max,
                latency_top2.unsqueeze(-1) / self.latency_max,
                bin_margin.unsqueeze(-1),
                entropy.unsqueeze(-1),
                torch.sigmoid(exist_aux_logit).unsqueeze(-1),
            ],
            dim=1,
        )
        calibration_logit = self.calibration_head(calibration_features).squeeze(-1)
        exist_logit = calibration_logit - 0.65 * no_wave_guard_logit

        return {
            "exist": exist_logit,
            "exist_aux": exist_aux_logit,
            "no_wave_guard": no_wave_guard_logit,
            "exist_prob": torch.sigmoid(exist_logit),
            "exist_aux_prob": torch.sigmoid(exist_aux_logit),
            "latency_bin_logits": bin_logits,
            "latency_bin_probs": bin_probs,
            "latency_residual_frac": residual_frac,
            "bin_latencies": bin_latencies,
            "latency_soft": latency_soft,
            "latency_raw": latency_top2,
            "latency": latency_top2,
            "latency_top2": latency_top2,
            "pred_bin_idx": pred_bin_idx,
            "top2_idx": top2_idx,
            "top2_probs": top2_probs_norm,
            "peak_weights": peak_weights,
        }

    def __repr__(self):
        mode = "ReferenceAware" if self.use_reference_pair else "SingleSignal"
        return f"ABRModel5({mode}, latency_max={self.latency_max})"


def build_model(model_id, **kwargs):
    if model_id == 5:
        return ABRModel5(**kwargs)
    raise ValueError(f"Unsupported model_id: {model_id}")
