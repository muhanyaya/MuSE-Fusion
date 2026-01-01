import os
import argparse
import cv2
import numpy as np
import torch
from tqdm import tqdm

from models.musefusion import MuSEFusion


@torch.no_grad()
def test(model, ir_dir, vis_dir, save_dir, device):
    model.eval()

    os.makedirs(save_dir, exist_ok=True)

    ir_images = sorted([f for f in os.listdir(ir_dir) if f.endswith(('.png', '.jpg', '.bmp'))])
    vis_images = sorted([f for f in os.listdir(vis_dir) if f.endswith(('.png', '.jpg', '.bmp'))])

    assert len(ir_images) == len(vis_images), "IR and VIS image counts must match"

    print(f"Testing on {len(ir_images)} image pairs...")

    for ir_name, vis_name in tqdm(zip(ir_images, vis_images), total=len(ir_images)):

        ir_path = os.path.join(ir_dir, ir_name)
        vis_path = os.path.join(vis_dir, vis_name)

        ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        vis = cv2.imread(vis_path, cv2.IMREAD_GRAYSCALE)

        ir_tensor = torch.from_numpy(ir.copy()).float().unsqueeze(0).unsqueeze(0) / 127.5 - 1
        vis_tensor = torch.from_numpy(vis.copy()).float().unsqueeze(0).unsqueeze(0) / 127.5 - 1

        ir_tensor = ir_tensor.to(device)
        vis_tensor = vis_tensor.to(device)


        fused, _ = model(ir_tensor, vis_tensor)

        fused = (fused + 1) * 127.5
        fused = torch.clamp(fused, 0, 255)
        fused = fused.squeeze().cpu().numpy().astype(np.uint8)

        save_path = os.path.join(save_dir, ir_name)
        cv2.imwrite(save_path, fused)

    print(f"Results saved to {save_dir}")


def main(args):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")


    print("Loading model...")
    model = MuSEFusion(base_channels=args.base_channels).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"--------------------------------------------------")
    print(f"Total Parameters:     {total_params}")
    print(f"Trainable Parameters: {trainable_params}")
    print(f"Model Size:           {total_params / 1e6:.4f} M") # 以百万(Million)为单位
    print(f"--------------------------------------------------")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from {args.checkpoint}")

    test(model, args.ir_dir, args.vis_dir, args.save_dir, device)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MuSE-Fusion Testing')

    parser.add_argument('--ir_dir', type=str, required=True, help='IR images directory')
    parser.add_argument('--vis_dir', type=str, required=True, help='VIS images directory')
    parser.add_argument('--save_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--base_channels', type=int, default=64, help='Base number of channels')

    args = parser.parse_args()
    main(args)