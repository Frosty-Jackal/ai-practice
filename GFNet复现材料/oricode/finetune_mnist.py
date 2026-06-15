import argparse
import os
import time
import math
import sys
import datetime
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.loss import LabelSmoothingCrossEntropy
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from timm.utils import NativeScaler, get_state_dict
from functools import partial
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from gfnet import GFNet, GFNetPyramid
import utils
from engine import train_one_epoch, evaluate


def get_args_parser():
    parser = argparse.ArgumentParser('GFNet MedMNIST Finetuning', add_help=False)
    parser.add_argument('--batch-size', default=512, type=int)
    parser.add_argument('--epochs', default=50, type=int)
    
    # Model parameters
    parser.add_argument('--arch', default='gfnet-h-b', type=str,
                        help='Name of model to train (only gfnet-h-b is supported for MedMNIST)')
    parser.add_argument('--input-size', default=32, type=int, help='images input size')
    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                        help='Dropout rate (default: 0.)')
    parser.add_argument('--drop-path', type=float, default=0.01, metavar='PCT',
                        help='Drop path rate (default: 0.1)')
    
    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip-grad', type=float, default=1, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                        help='weight decay (default: 0.05)')
    
    # Learning rate schedule parameters
    parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER',
                        help='LR scheduler (default: "cosine"')
    parser.add_argument('--lr', type=float, default=2e-4, metavar='LR',
                        help='learning rate (default: 2e-4)')
    parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct',
                        help='learning rate noise on/off epoch percentages')
    parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT',
                        help='learning rate noise limit percent (default: 0.67)')
    parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV',
                        help='learning rate noise std-dev (default: 1.0)')
    parser.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR',
                        help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min-lr', type=float, default=1e-5, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')
    parser.add_argument('--decay-epochs', type=float, default=30, metavar='N',
                        help='epoch interval to decay LR')
    parser.add_argument('--warmup-epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N',
                        help='epochs to cooldown LR at min_lr, after cyclic schedule ends')
    parser.add_argument('--patience-epochs', type=int, default=10, metavar='N',
                        help='patience epochs for Plateau LR scheduler (default: 10')
    parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE',
                        help='LR decay rate (default: 0.1)')
    
    # Augmentation parameters
    parser.add_argument('--color-jitter', type=float, default=0.01, metavar='PCT',
                        help='Color jitter factor (default: 0.4)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + \
                             "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.02, help='Label smoothing (default: 0.1)')
    parser.add_argument('--train-interpolation', type=str, default='bicubic',
                        help='Training interpolation (random, bilinear, bicubic default: "bicubic")')
    
    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.01, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')
    
    # * Finetuning params
    parser.add_argument('--finetune', default='./gfnet-h-b.pth', help='finetune from checkpoint')
    
    # Dataset parameters
    parser.add_argument('--data-path', default='./data', type=str,
                        help='dataset path')
    parser.add_argument('--output_dir', default='./logs/gfnet-h-b-medmnist',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--pin-mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem',
                        help='')
    parser.set_defaults(pin_mem=True)
    
    return parser


def build_transform(is_train, args):
    resize_im = args.input_size > 32
    if is_train:
        transform = transforms.Compose([
            transforms.Resize((args.input_size, args.input_size), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomCrop(args.input_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        ])
        return transform
    
    t = []
    if resize_im:
        size = int((256 / 224) * args.input_size)
        t.append(
            transforms.Resize(size, interpolation=InterpolationMode.BICUBIC),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(args.input_size))
    else:
        t.append(transforms.Resize((args.input_size, args.input_size), interpolation=InterpolationMode.BICUBIC))
    
    t.append(transforms.Grayscale(num_output_channels=3))
    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)


def build_dataset(is_train, args):
    transform = build_transform(is_train, args)
    dataset = datasets.MNIST(args.data_path, train=is_train, transform=transform, download=True)
    nb_classes = 10
    return dataset, nb_classes


def main(args):
    utils.init_distributed_mode(args)
    
    print(args)
    
    device = torch.device(args.device)
    
    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    cudnn.benchmark = True
    
    dataset_train, args.nb_classes = build_dataset(is_train=True, args=args)
    dataset_val, _ = build_dataset(is_train=False, args=args)
    
    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=int(1.5 * args.batch_size),
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )
    
    print(f"Creating model: {args.arch}")
    print(f"Available models: ['gfnet-h-b']")
    print(f"args.arch value: '{args.arch}'")
    print(f"args.arch type: {type(args.arch)}")
    
    if args.arch == 'gfnet-h-b':
        model = GFNetPyramid(
            img_size=args.input_size, 
            patch_size=4, embed_dim=[96, 192, 384, 768], depth=[3, 3, 27, 3],
            mlp_ratio=[4, 4, 4, 4],
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_path_rate=0.01, init_values=1e-6
        )
    else:
        raise NotImplementedError(f"Model {args.arch} not implemented")
    
    # Modify the head for MedMNIST (10 classes)
    model.head = nn.Linear(model.head.in_features, args.nb_classes)
    
    # Print model input requirements
    print(f"Model expects input channels: {model.patch_embed[0].proj.in_channels}")
    
    if args.finetune:
        if args.finetune.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.finetune, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.finetune, map_location='cpu')
        
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()
        
        # Remove head weights from checkpoint
        for k in ['head.weight', 'head.bias', 'head_dist.weight', 'head_dist.bias', 'aux_head.weight', 'aux_head.bias']:
            if k in checkpoint_model:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
        
        # Adjust position embedding
        if 'pos_embed' in checkpoint_model:
            pos_embed_checkpoint = checkpoint_model['pos_embed']
            embedding_size = pos_embed_checkpoint.shape[-1]
            num_patches = state_dict['pos_embed'].shape[1] - 1  # subtract 1 for cls token
            num_patches_checkpoint = pos_embed_checkpoint.shape[1] - 1
            
            if num_patches != num_patches_checkpoint:
                print(f"Adjusting position embedding from {num_patches_checkpoint} to {num_patches}")
                print(f"Position embedding shape in checkpoint: {pos_embed_checkpoint.shape}")
                print(f"Position embedding shape in model: {state_dict['pos_embed'].shape}")
                
                # Remove cls token
                pos_embed_checkpoint = pos_embed_checkpoint[:, 1:]
                
                # Handle case where num_patches_checkpoint is not a perfect square
                try:
                    h = w = int(math.sqrt(num_patches_checkpoint))
                    if h * w != num_patches_checkpoint:
                        raise ValueError(f"num_patches_checkpoint {num_patches_checkpoint} is not a perfect square")
                except:
                    # Fallback to reshaping as 1D
                    print(f"Warning: num_patches_checkpoint {num_patches_checkpoint} is not a perfect square, using linear interpolation")
                    pos_embed_checkpoint = pos_embed_checkpoint.reshape(1, num_patches_checkpoint, embedding_size)
                    pos_embed_checkpoint = nn.functional.interpolate(
                        pos_embed_checkpoint.permute(0, 2, 1), size=num_patches,
                        mode='linear', align_corners=False)
                    pos_embed_checkpoint = pos_embed_checkpoint.permute(0, 2, 1)
                else:
                    # Reshape and interpolate
                    pos_embed_checkpoint = pos_embed_checkpoint.reshape(1, h, w, embedding_size)
                    pos_embed_checkpoint = pos_embed_checkpoint.permute(0, 3, 1, 2)
                    pos_embed_checkpoint = nn.functional.interpolate(
                        pos_embed_checkpoint, size=(int(math.sqrt(num_patches)), int(math.sqrt(num_patches))),
                        mode='bicubic', align_corners=False)
                    pos_embed_checkpoint = pos_embed_checkpoint.permute(0, 2, 3, 1)
                    pos_embed_checkpoint = pos_embed_checkpoint.flatten(1, 2)
                
                # Add back cls token
                new_pos_embed = torch.cat((state_dict['pos_embed'][:, :1], pos_embed_checkpoint), dim=1)
                checkpoint_model['pos_embed'] = new_pos_embed
        
        # Adjust filter weights
        for k in list(checkpoint_model.keys()):
            if 'filter.complex_weight' in k:
                filter_checkpoint = checkpoint_model[k]
                filter_state = state_dict[k]
                
                if filter_checkpoint.shape != filter_state.shape:
                    print(f"Adjusting filter {k} from {filter_checkpoint.shape} to {filter_state.shape}")
                    
                    # Interpolate filter weights
                    filter_checkpoint = filter_checkpoint.permute(2, 0, 1, 3)
                    filter_checkpoint = filter_checkpoint.reshape(filter_checkpoint.shape[0], filter_checkpoint.shape[1], filter_checkpoint.shape[2], 2)
                    filter_checkpoint_real = filter_checkpoint[..., 0]
                    filter_checkpoint_imag = filter_checkpoint[..., 1]
                    
                    filter_checkpoint_real = nn.functional.interpolate(
                        filter_checkpoint_real.unsqueeze(0), size=filter_state.shape[:2],
                        mode='bicubic', align_corners=False)
                    filter_checkpoint_imag = nn.functional.interpolate(
                        filter_checkpoint_imag.unsqueeze(0), size=filter_state.shape[:2],
                        mode='bicubic', align_corners=False)
                    
                    filter_checkpoint = torch.stack([filter_checkpoint_real.squeeze(0), filter_checkpoint_imag.squeeze(0)], dim=-1)
                    filter_checkpoint = filter_checkpoint.permute(1, 2, 0, 3)
                    
                    checkpoint_model[k] = filter_checkpoint
        
        # Load pretrained weights
        model.load_state_dict(checkpoint_model, strict=False)
        print(f"Loaded pretrained weights from {args.finetune}")
    
    model.to(device)
    
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)
    
    # Optimizer
    linear_scaled_lr = args.lr * args.batch_size * utils.get_world_size() / 512.0
    args.lr = linear_scaled_lr
    optimizer = create_optimizer(args, model_without_ddp)
    loss_scaler = NativeScaler()
    
    # Scheduler
    lr_scheduler, _ = create_scheduler(args, optimizer)
    
    # Criterion
    class WrappedLabelSmoothingCrossEntropy(nn.Module):
        def __init__(self, smoothing=0.1):
            super().__init__()
            self.criterion = LabelSmoothingCrossEntropy(smoothing=smoothing)
        
        def forward(self, samples, outputs, targets):
            return self.criterion(outputs, targets)
    
    criterion = WrappedLabelSmoothingCrossEntropy(smoothing=args.smoothing)
    
    # Resume training
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
    
    # Evaluation only
    if args.eval:
        test_stats = evaluate(data_loader_val, model, device)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        return
    
    # Training loop
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    
    # Visualization tracking
    train_losses = []
    val_losses = []
    val_accuracies = []
    learning_rates = []
    
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, None, None
        )
        
        lr_scheduler.step(epoch)
        
        # Track training metrics
        train_losses.append(train_stats['loss'])
        # Training accuracy is not computed during training phase
        learning_rates.append(optimizer.param_groups[0]['lr'])
        
        # Evaluation
        test_stats = evaluate(data_loader_val, model, device)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        max_accuracy = max(max_accuracy, test_stats['acc1'])
        print(f'Max accuracy: {max_accuracy:.2f}%')
        
        # Track validation metrics
        val_losses.append(test_stats['loss'])
        val_accuracies.append(test_stats['acc1'])
        
        # Save checkpoint
        if args.output_dir and utils.is_main_process():
            checkpoint_paths = [os.path.join(args.output_dir, 'checkpoint.pth')]
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'scaler': loss_scaler.state_dict(),
                    'args': args,
                }, checkpoint_path)
        
        print(f"Epoch {epoch} complete")
    
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f'Training time {total_time_str}')
    
    # Generate visualizations
    if utils.is_main_process():
        epochs = range(args.start_epoch, args.epochs)
        
        # Plot Loss
        plt.figure(figsize=(12, 6))
        plt.plot(epochs, train_losses, label='Training Loss', color='blue', linewidth=2)
        plt.plot(epochs, val_losses, label='Validation Loss', color='red', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training and Validation Loss', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.tight_layout()
        loss_plot_path = os.path.join(args.output_dir, 'loss_plot.png')
        plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Loss plot saved to {loss_plot_path}")
        
        # Plot Accuracy
        plt.figure(figsize=(12, 6))
        plt.plot(epochs, val_accuracies, label='Validation Accuracy', color='red', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.title('Validation Accuracy', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.ylim(0, 100)
        plt.tight_layout()
        acc_plot_path = os.path.join(args.output_dir, 'accuracy_plot.png')
        plt.savefig(acc_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Accuracy plot saved to {acc_plot_path}")
        
        # Plot Learning Rate
        plt.figure(figsize=(12, 6))
        plt.plot(epochs, learning_rates, label='Learning Rate', color='green', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.title('Learning Rate Schedule', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.tight_layout()
        lr_plot_path = os.path.join(args.output_dir, 'lr_plot.png')
        plt.savefig(lr_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Learning rate plot saved to {lr_plot_path}")
        
        # Combined plot
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 18))
        
        # Loss
        ax1.plot(epochs, train_losses, label='Training Loss', color='blue', linewidth=2)
        ax1.plot(epochs, val_losses, label='Validation Loss', color='red', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training and Validation Loss', fontsize=14)
        ax1.legend(fontsize=10)
        ax1.grid(alpha=0.3)
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
        
        # Accuracy
        ax2.plot(epochs, val_accuracies, label='Validation Accuracy', color='red', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Validation Accuracy', fontsize=14)
        ax2.legend(fontsize=10)
        ax2.grid(alpha=0.3)
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.set_ylim(0, 100)
        
        # Learning Rate
        ax3.plot(epochs, learning_rates, label='Learning Rate', color='green', linewidth=2)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Learning Rate', fontsize=12)
        ax3.set_title('Learning Rate Schedule', fontsize=14)
        ax3.legend(fontsize=10)
        ax3.grid(alpha=0.3)
        ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
        
        plt.tight_layout()
        combined_plot_path = os.path.join(args.output_dir, 'combined_plot.png')
        plt.savefig(combined_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Combined plot saved to {combined_plot_path}")
        
        # Save metrics to text file
        metrics_path = os.path.join(args.output_dir, 'training_metrics.txt')
        with open(metrics_path, 'w') as f:
            f.write(f"Training completed in {total_time_str}\n")
            f.write(f"Max Validation Accuracy: {max_accuracy:.2f}%\n\n")
            f.write("Epoch, Train Loss, Val Loss, Val Acc, LR\n")
            for i, epoch in enumerate(epochs):
                f.write(f"{epoch}, {train_losses[i]:.4f}, {val_losses[i]:.4f}, {val_accuracies[i]:.2f}, {learning_rates[i]:.6f}\n")
        print(f"Metrics saved to {metrics_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('GFNet MedMNIST Finetuning', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    main(args)