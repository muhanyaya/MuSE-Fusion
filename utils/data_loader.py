import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
class IVIFDataset(Dataset):
    def __init__(self, ir_dir, vis_dir, patch_size=128, transform=None, is_train=True):
        self.ir_dir = ir_dir
        self.vis_dir = vis_dir
        self.patch_size = patch_size
        self.is_train = is_train

        self.ir_images = sorted([f for f in os.listdir(ir_dir) if f.endswith(('.png', '.jpg', '.bmp'))])
        self.vis_images = sorted([f for f in os.listdir(vis_dir) if f.endswith(('.png', '.jpg', '.bmp'))])

        assert len(self.ir_images) == len(self.vis_images), "IR and VIS image counts must match"

        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])  
            ])
        else:
            self.transform = transform

        print(f"[Dataset] Loaded {len(self.ir_images)} image pairs from {ir_dir}")

    def __len__(self):
        return len(self.ir_images)

    def __getitem__(self, idx):
        ir_path = os.path.join(self.ir_dir, self.ir_images[idx])
        vis_path = os.path.join(self.vis_dir, self.vis_images[idx])

        ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        vis = cv2.imread(vis_path, cv2.IMREAD_GRAYSCALE)

        if self.is_train:
            ir, vis = self._random_crop(ir, vis, self.patch_size)
            ir, vis = self._augment(ir, vis)

        ir = self.transform(ir)
        vis = self.transform(vis)

        return {'ir': ir, 'vis': vis, 'name': self.ir_images[idx]}

    def _random_crop(self, ir, vis, patch_size):
        h, w = ir.shape
        if h < patch_size or w < patch_size:
            ir = cv2.resize(ir, (patch_size, patch_size))
            vis = cv2.resize(vis, (patch_size, patch_size))
            return ir, vis

        top = np.random.randint(0, h - patch_size)
        left = np.random.randint(0, w - patch_size)

        ir = ir[top:top + patch_size, left:left + patch_size]
        vis = vis[top:top + patch_size, left:left + patch_size]

        return ir, vis

    def _augment(self, ir, vis):

        if np.random.rand() > 0.5:
            ir = cv2.flip(ir, 1)
            vis = cv2.flip(vis, 1)

        if np.random.rand() > 0.5:
            ir = cv2.flip(ir, 0)
            vis = cv2.flip(vis, 0)

        if np.random.rand() > 0.5:
            k = np.random.randint(1, 4)
            ir = np.rot90(ir, k).copy()
            vis = np.rot90(vis, k).copy()

        return ir, vis

def generate_edge_pseudo_labels(vis_images, device='cuda'):

    B, C, H, W = vis_images.shape

    percentile_thresholds = {
        'low': (15, 65),
        'mid': (20, 70),
        'high': (25, 75)
    }

    edge_labels = {}

    for key, (p_lower, p_upper) in percentile_thresholds.items():
        batch_edges = []

        for i in range(B):
            img_tensor = vis_images[i, 0]
            img = img_tensor.cpu().numpy()
            img = ((img + 1) * 127.5).astype(np.uint8)

            v_lower = np.percentile(img, p_lower)
            v_upper = np.percentile(img, p_upper)


            t1 = int(v_lower)
            t2 = int(v_upper)

            if t1 >= t2:
                t2 = t1 + 1


            edges = cv2.Canny(img, t1, t2)

            edges = edges.astype(np.float32) / 255.0

            batch_edges.append(edges)

        edge_tensor = torch.from_numpy(np.array(batch_edges)).unsqueeze(1).float().to(device)
        edge_labels[key] = edge_tensor

    return edge_labels

def get_data_loaders(train_ir_dir, train_vis_dir,
                     val_ir_dir=None, val_vis_dir=None,
                     batch_size=8, patch_size=128, num_workers=4):


    train_dataset = IVIFDataset(
        train_ir_dir, train_vis_dir,
        patch_size=patch_size,
        is_train=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )


    val_loader = None
    if val_ir_dir is not None and val_vis_dir is not None:
        val_dataset = IVIFDataset(
            val_ir_dir, val_vis_dir,
            patch_size=None,
            is_train=False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers
        )

    return train_loader, val_loader