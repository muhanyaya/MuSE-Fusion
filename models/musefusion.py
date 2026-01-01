import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import AsymmetricConvBlock, AEFS, EGIM
class EdgeEncoder(nn.Module):


    def __init__(self, in_channels=1, base_channels=64):
        super(EdgeEncoder, self).__init__()


        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        self.layer1 = nn.Sequential(
            AsymmetricConvBlock(base_channels, base_channels),
            AsymmetricConvBlock(base_channels, base_channels)
        )


        self.down1 = nn.MaxPool2d(2, 2)
        self.layer2 = nn.Sequential(
            AsymmetricConvBlock(base_channels, base_channels * 2),
            AsymmetricConvBlock(base_channels * 2, base_channels * 2)
        )


        self.down2 = nn.MaxPool2d(2, 2)
        self.layer3 = nn.Sequential(
            AsymmetricConvBlock(base_channels * 2, base_channels * 4),
            AsymmetricConvBlock(base_channels * 4, base_channels * 4)
        )


        self.edge_head1 = nn.Conv2d(base_channels, 1, 1)
        self.edge_head2 = nn.Conv2d(base_channels * 2, 1, 1)
        self.edge_head3 = nn.Conv2d(base_channels * 4, 1, 1)

    def forward(self, x):
        init_feat = self.init_conv(x)

        feat1 = self.layer1(init_feat)  # [B, 64, H, W]

        down1 = self.down1(feat1)
        feat2 = self.layer2(down1)  # [B, 128, H/2, W/2]

        down2 = self.down2(feat2)
        feat3 = self.layer3(down2)  # [B, 256, H/4, W/4]


        edge1 = self.edge_head1(feat1)
        edge2 = F.interpolate(self.edge_head2(feat2),
                              size=edge1.shape[2:],
                              mode='bilinear',
                              align_corners=False)
        edge3 = F.interpolate(self.edge_head3(feat3),
                              size=edge1.shape[2:],
                              mode='bilinear',
                              align_corners=False)

        return {
            'feat1': feat1,
            'feat2': feat2,
            'feat3': feat3,
            'edge1': edge1,
            'edge2': edge2,
            'edge3': edge3
        }


class FusionEncoder(nn.Module):
    """主融合流编码器"""

    def __init__(self, in_channels=1, base_channels=64):
        super(FusionEncoder, self).__init__()

        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # Layer 1
        self.layer1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # Layer 2
        self.down1 = nn.MaxPool2d(2, 2)
        self.layer2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )

        # Layer 3
        self.down2 = nn.MaxPool2d(2, 2)
        self.layer3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        init_feat = self.init_conv(x)

        feat1 = self.layer1(init_feat)

        down1 = self.down1(feat1)
        feat2 = self.layer2(down1)

        down2 = self.down2(feat2)
        feat3 = self.layer3(down2)

        return feat1, feat2, feat3


class FusionDecoder(nn.Module):

    def __init__(self, base_channels=64):
        super(FusionDecoder, self).__init__()

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 1, 1),
            nn.Tanh()
        )

    def forward(self, feat1, feat2, feat3):

        x = self.up3(feat3)
        x = x + feat2

        x = self.up2(x)
        x = x + feat1

        out = self.final_conv(x)
        return out


class MuSEFusion(nn.Module):

    def __init__(self, base_channels=64):
        super(MuSEFusion, self).__init__()

        print(f"[MuSE-Fusion] Initializing with base_channels={base_channels}")

        self.edge_encoder = EdgeEncoder(in_channels=1, base_channels=base_channels)

        self.ir_encoder = FusionEncoder(in_channels=1, base_channels=base_channels)
        self.vis_encoder = FusionEncoder(in_channels=1, base_channels=base_channels)

        self.aefs1 = AEFS()
        self.aefs2 = AEFS()
        self.aefs3 = AEFS()

        self.egim1 = EGIM(base_channels, reduction=16)
        self.egim2 = EGIM(base_channels * 2, reduction=16)
        self.egim3 = EGIM(base_channels * 4, reduction=16)

        self.decoder = FusionDecoder(base_channels)

        self._print_model_info()

    def _print_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[MuSE-Fusion] Total parameters: {total_params / 1e6:.2f}M")
        print(f"[MuSE-Fusion] Trainable parameters: {trainable_params / 1e6:.2f}M")

    def forward(self, ir, vis):

        edge_outputs = self.edge_encoder(vis)


        ir_feat1, ir_feat2, ir_feat3 = self.ir_encoder(ir)
        vis_feat1, vis_feat2, vis_feat3 = self.vis_encoder(vis)


        screened_edge1, consistency1 = self.aefs1(edge_outputs['feat1'], vis_feat1)
        fused_feat1 = self.egim1(ir_feat1, vis_feat1, screened_edge1)


        screened_edge2, consistency2 = self.aefs2(edge_outputs['feat2'], vis_feat2)
        fused_feat2 = self.egim2(ir_feat2, vis_feat2, screened_edge2)

        screened_edge3, consistency3 = self.aefs3(edge_outputs['feat3'], vis_feat3)
        fused_feat3 = self.egim3(ir_feat3, vis_feat3, screened_edge3)


        fused = self.decoder(fused_feat1, fused_feat2, fused_feat3)

        return fused, edge_outputs