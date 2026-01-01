import torch
import torch.nn as nn


class AsymmetricConvBlock(nn.Module):


    def __init__(self, in_channels, out_channels):
        super(AsymmetricConvBlock, self).__init__()
        self.conv_1x3 = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_3x1 = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv_1x3(x)
        x2 = self.conv_3x1(x)
        out = self.bn(x1 + x2)
        out = self.relu(out)
        return out


class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return out


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        return out


class CASA(nn.Module):

    def __init__(self, channels, reduction=16):
        super(CASA, self).__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class AEFS(nn.Module):

    def __init__(self, epsilon=1e-7):
        super(AEFS, self).__init__()
        self.epsilon = epsilon
        self.sigmoid = nn.Sigmoid()

    def forward(self, edge_feat, vis_feat):

        P_e = self.sigmoid(edge_feat)
        P_v = self.sigmoid(vis_feat)

        intersection = P_e * P_v
        union = P_e + P_v - intersection + self.epsilon
        consistency_map = intersection / union

        screened_edge = edge_feat * consistency_map

        return screened_edge, consistency_map


class EGIM(nn.Module):

    def __init__(self, channels, reduction=16):
        super(EGIM, self).__init__()
        self.edge_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

        # Channel-Spatial Attention
        self.casa = CASA(channels, reduction)

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, ir_feat, vis_feat, edge_feat):

        W_att = self.sigmoid(self.edge_proj(edge_feat))

        F_mod = (ir_feat * W_att) + (vis_feat * W_att)

        F_mod = self.casa(F_mod)
        F_mod = self.fusion_conv(F_mod)

        F_out = self.relu(F_mod + ir_feat + vis_feat)

        return F_out