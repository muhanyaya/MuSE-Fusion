import torch
import torch.nn as nn
import torch.nn.functional as F
class MuSELoss(nn.Module):
    """
    L_total = L_fus + L_edge
    L_fus = L_int + L_grad
    """

    def __init__(self,
                 alpha_int=1.0,
                 alpha_grad=10.0,
                 alpha_edge=1.0):
        super(MuSELoss, self).__init__()
        self.alpha_int = alpha_int
        self.alpha_grad = alpha_grad
        self.alpha_edge = alpha_edge

        self.register_buffer('sobel_x', torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=torch.float32
        ).view(1, 1, 3, 3))

        self.register_buffer('sobel_y', torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            dtype=torch.float32
        ).view(1, 1, 3, 3))

    def intensity_loss(self, fused, ir, vis):
        """
        L_int = ||I_f - max(I_ir, I_vis)||_1 + ||M_sal ⊙ (I_f - I_ir)||_1
        """
        max_iv = torch.max(ir, vis)
        loss_max = F.l1_loss(fused, max_iv)

        mask_sal = (ir > vis).float()
        loss_sal = F.l1_loss(mask_sal * fused, mask_sal * ir)

        return loss_max + loss_sal

    def compute_gradient(self, img):
        grad_x = F.conv2d(img, self.sobel_x, padding=1)
        grad_y = F.conv2d(img, self.sobel_y, padding=1)
        grad = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
        return grad

    def gradient_loss(self, fused, ir, vis):
        """
        L_grad = ||∇I_f - max(|∇I_ir|, |∇I_vis|)||_1
        """
        grad_fused = self.compute_gradient(fused)
        grad_ir = self.compute_gradient(ir)
        grad_vis = self.compute_gradient(vis)
        grad_max = torch.max(grad_ir, grad_vis)

        return F.l1_loss(grad_fused, grad_max)

    def edge_loss(self, edge_preds, edge_labels):
        """
        使用Weighted Binary Cross-Entropy
        """
        pos_count = edge_labels.sum()
        neg_count = (edge_labels == 0).float().sum()
        pos_weight = neg_count / (pos_count + 1e-6)
        pos_weight = torch.clamp(pos_weight, min=1.0, max=10.0)

        # BCE with logits
        loss = F.binary_cross_entropy_with_logits(
            edge_preds, edge_labels,
            pos_weight=pos_weight
        )

        return loss

    def forward(self, fused, ir, vis, edge_outputs, edge_labels):
        loss_int = self.intensity_loss(fused, ir, vis)
        loss_grad = self.gradient_loss(fused, ir, vis)
        loss_fus = self.alpha_int * loss_int + self.alpha_grad * loss_grad


        loss_edge = 0
        if edge_labels is not None:
            loss_edge1 = self.edge_loss(edge_outputs['edge1'], edge_labels['mid'])
            loss_edge2 = self.edge_loss(edge_outputs['edge2'], edge_labels['mid'])
            loss_edge3 = self.edge_loss(edge_outputs['edge3'], edge_labels['mid'])
            loss_edge = (loss_edge1 + loss_edge2 + loss_edge3) / 3.0

        total_loss = loss_fus + self.alpha_edge * loss_edge

        return {
            'total': total_loss,
            'intensity': loss_int,
            'gradient': loss_grad,
            'edge': loss_edge,
            'fusion': loss_fus
        }