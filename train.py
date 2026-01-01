import os
import argparse
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.musefusion import MuSEFusion
from models.losses import MuSELoss
from utils.data_loader import get_data_loaders, generate_edge_pseudo_labels


def train_one_epoch(model, train_loader, criterion, optimizer, epoch, device, writer):
    model.train()
    total_loss = 0
    losses_dict = {'total': 0, 'intensity': 0, 'gradient': 0, 'edge': 0}

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, data in enumerate(pbar):
        ir = data['ir'].to(device)
        vis = data['vis'].to(device)

        edge_labels = generate_edge_pseudo_labels(vis, device)


        fused, edge_outputs = model(ir, vis)

        losses = criterion(fused, ir, vis, edge_outputs, edge_labels)

        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for key in losses_dict.keys():
            losses_dict[key] += losses[key].item()

        pbar.set_postfix({
            'loss': f"{losses['total'].item():.4f}",
            'int': f"{losses['intensity'].item():.4f}",
            'grad': f"{losses['gradient'].item():.4f}",
            'edge': f"{losses['edge'].item():.4f}"
        })

        global_step = epoch * len(train_loader) + batch_idx
        if batch_idx % 10 == 0:
            for key, value in losses.items():
                writer.add_scalar(f'Loss/{key}', value.item(), global_step)

    for key in losses_dict.keys():
        losses_dict[key] /= len(train_loader)

    return losses_dict


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, 'checkpoints'), exist_ok=True)

    writer = SummaryWriter(os.path.join(args.save_dir, 'logs'))

    print("Loading datasets...")
    train_loader, val_loader = get_data_loaders(
        train_ir_dir=args.train_ir_dir,
        train_vis_dir=args.train_vis_dir,
        val_ir_dir=args.val_ir_dir,
        val_vis_dir=args.val_vis_dir,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers
    )

    print("Initializing model...")
    model = MuSEFusion(base_channels=args.base_channels).to(device)

    criterion = MuSELoss(
        alpha_int=args.alpha_int,
        alpha_grad=args.alpha_grad,
        alpha_edge=args.alpha_edge
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )

    print(f"Start training for {args.epochs} epochs...")
    best_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        losses = train_one_epoch(
            model, train_loader, criterion, optimizer,
            epoch, device, writer
        )

        print(f"\nEpoch {epoch}/{args.epochs} - "
              f"Loss: {losses['total']:.4f}, "
              f"Int: {losses['intensity']:.4f}, "
              f"Grad: {losses['gradient']:.4f}, "
              f"Edge: {losses['edge']:.4f}")

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('LR', current_lr, epoch)

        if losses['total'] < best_loss:
            best_loss = losses['total']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
            }, os.path.join(args.save_dir, 'checkpoints', 'best_model.pth'))
            print(f"✓ Best model saved (loss: {best_loss:.4f})")

        if epoch % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(args.save_dir, 'checkpoints', f'model_epoch_{epoch}.pth'))

    writer.close()
    print("Training completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MuSE-Fusion Training')

    parser.add_argument('--train_ir_dir', type=str, required=True, help='Training IR images directory')
    parser.add_argument('--train_vis_dir', type=str, required=True, help='Training VIS images directory')
    parser.add_argument('--val_ir_dir', type=str, default=None, help='Validation IR images directory')
    parser.add_argument('--val_vis_dir', type=str, default=None, help='Validation VIS images directory')

    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--patch_size', type=int, default=128, help='Training patch size')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')

    parser.add_argument('--base_channels', type=int, default=64, help='Base number of channels')

    parser.add_argument('--alpha_int', type=float, default=1.0, help='Weight for intensity loss')
    parser.add_argument('--alpha_grad', type=float, default=10.0, help='Weight for gradient loss')
    parser.add_argument('--alpha_edge', type=float, default=1.0, help='Weight for edge loss')

    parser.add_argument('--save_dir', type=str, default='./experiments', help='Save directory')
    parser.add_argument('--save_interval', type=int, default=25, help='Checkpoint save interval')

    args = parser.parse_args()
    main(args)