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
from timm.utils import accuracy


def get_args_parser():
    parser = argparse.ArgumentParser('GFNet MedMNIST Finetuning', add_help=False)
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    
    # Model parameters
    parser.add_argument('--arch', default='gfnet-h-b', type=str,
                        help='Name of model to train')
    parser.add_argument('--input-size', default=32, type=int, help='images input size')
    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                        help='Dropout rate (default: 0.)')
    parser.add_argument('--drop-path', type=float, default=0.1, metavar='PCT',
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
    parser.add_argument('--weight-decay', type=float, default=0.05,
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
    parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT',
                        help='Color jitter factor (default: 0.4)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + \
                             "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1, help='Label smoothing (default: 0.1)')
    parser.add_argument('--train-interpolation', type=str, default='bicubic',
                        help='Training interpolation (random, bilinear, bicubic default: "bicubic")')
    
    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')
    
    # * Finetuning params
    parser.add_argument('--finetune', default='gfnet-h-b.pth', help='finetune from checkpoint')
    
    # Dataset parameters
    parser.add_argument('--data-path', default='./data', type=str,
                        help='dataset path')
    parser.add_argument('--output_dir', default='./logs/gfnet-h-b-medmnist',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cpu',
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
    target_size = 32  # Model expects 32x32 input
    if is_train:
        transform = transforms.Compose([
            transforms.Resize((target_size, target_size)),
            transforms.RandomCrop(target_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        return transform
    
    t = []
    t.append(transforms.Resize((target_size, target_size)))
    t.append(transforms.ToTensor())
    t.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    return transforms.Compose(t)


def build_dataset(is_train, args):
    transform = build_transform(is_train, args)
    # Use MedMNIST dataset
    import medmnist
    dataset = medmnist.PathMNIST(split='train' if is_train else 'val', transform=transform, download=False, root=args.data_path)
    nb_classes = 9
    
    # Verify dataset and labels
    print(f"Dataset size: {len(dataset)}")
    if len(dataset) > 0:
        sample, label = dataset[0]
        print(f"Sample shape: {sample.shape}")
        print(f"Label shape: {label.shape}, Label value: {label}")
        
        # Check if labels are one-hot encoded
        if label.ndim == 2:
            print("Labels are one-hot encoded")
        else:
            print("Labels are class indices")
    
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
    
    if args.arch == 'gfnet-h-b':
        model = GFNetPyramid(
            img_size=args.input_size, 
            patch_size=4, embed_dim=[96, 192, 384, 768], depth=[3, 3, 27, 3],
            mlp_ratio=[4, 4, 4, 4],
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_path_rate=0.4, init_values=1e-6
        )
    else:
        raise NotImplementedError
    
    # Modify the head for MedMNIST (9 classes)
    model.head = nn.Linear(model.head.in_features, args.nb_classes)
    
    if args.finetune:
        if args.finetune.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.finetune, map_location='cpu', check_hash=True
            )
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
                    
                    # Remove filter from checkpoint if target size is invalid
                    if filter_state.shape[0] == 0 or filter_state.shape[1] == 0:
                        print(f"Removing filter {k} from checkpoint with invalid target size {filter_state.shape[:2]}")
                        del checkpoint_model[k]
                        continue
                    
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
        load_result = model.load_state_dict(checkpoint_model, strict=False)
        print(f"Loaded pretrained weights from {args.finetune}")
        print(f"Missing keys: {load_result.missing_keys}")
        print(f"Unexpected keys: {load_result.unexpected_keys}")
    
    model.to(device)
    
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"number of params: {n_parameters}")
    
    linear_scaled_lr = args.lr * args.batch_size * utils.get_world_size() / 512.0
    args.lr = max(linear_scaled_lr, 1e-4)  # 增加最小学习率限制，从1e-5改为1e-4
    optimizer = create_optimizer(args, model_without_ddp)
    loss_scaler = NativeScaler()
    
    lr_scheduler, _ = create_scheduler(args, optimizer)
    
    # Criterion
    criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True
            )
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            loss_scaler.load_state_dict(checkpoint['scaler'])
    
    if args.eval:
        # Modify evaluate to work without CUDA
        @torch.no_grad()
        def evaluate_no_cuda(data_loader, model, device):
            criterion = torch.nn.CrossEntropyLoss()

            metric_logger = utils.MetricLogger(delimiter="  ")
            header = 'Test:'

            # switch to evaluation mode
            model.eval()

            for images, target in metric_logger.log_every(data_loader, 10, header):
                images = images.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                # compute output
                output = model(images)
                
                # Ensure targets are class indices (squeeze the extra dimension)
                if target.dim() == 2:
                    target = target.squeeze(1)
                
                loss = criterion(output, target)

                # Verify target shape and type
                print(f"Target shape: {target.shape}, Target type: {target.dtype}")
                print(f"Output shape: {output.shape}")
                
                # Calculate accuracy
                acc1, acc5 = accuracy(output, target, topk=(1, 5))
                
                print(f"Batch acc1: {acc1.item()}, acc5: {acc5.item()}")

                batch_size = images.shape[0]
                metric_logger.update(loss=loss.item())
                metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
                metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
            # gather the stats from all processes
            metric_logger.synchronize_between_processes()
            print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
                  .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

            return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
        
        # Evaluation
        test_stats = evaluate_no_cuda(data_loader_val, model, device)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        return
    
    # Modify train_one_epoch to work without CUDA
    def train_one_epoch_no_cuda(model, criterion, data_loader, optimizer, device, epoch, loss_scaler, max_norm=0, model_ema=None, mixup_fn=None, set_training_mode=True):
        model.train(set_training_mode)
        metric_logger = utils.MetricLogger(delimiter="  ")
        metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
        header = 'Epoch: [{}]'.format(epoch)
        print_freq = 10

        for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if mixup_fn is not None:
                samples, targets = mixup_fn(samples, targets)

            outputs = model(samples)
            # Ensure targets are class indices (squeeze the extra dimension)
            if targets.dim() == 2:
                targets = targets.squeeze(1)
            loss = criterion(outputs, targets)

            loss_value = loss.item()

            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                sys.exit(1)

            optimizer.zero_grad()

            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                            parameters=model.parameters(), create_graph=is_second_order)
        
            if model_ema is not None:
                model_ema.update(model)

            metric_logger.update(loss=loss_value)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        print("Averaged stats:", metric_logger)
        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    
    # Create local evaluate function that handles multi-target labels
    @torch.no_grad()
    def evaluate_local(data_loader, model, device, epoch=0):
        metric_logger = utils.MetricLogger(delimiter="  ")
        header = 'Test:'

        # switch to evaluation mode
        model.eval()

        # Visualization parameters
        visualize = True
        visualize_samples = 10
        visualize_count = 0

        for images, target in metric_logger.log_every(data_loader, 10, header):
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            # compute output
            output = model(images)
            # Ensure targets are class indices (squeeze the extra dimension)
            if target.dim() == 2:
                target = target.squeeze(1)
            loss = criterion(output, target)

            acc1, acc5 = accuracy(output, target, topk=(1, 5))

            batch_size = images.shape[0]
            metric_logger.update(loss=loss.item())
            metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
            metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
            
            # Visualization
            if visualize and visualize_count < visualize_samples:
                # Denormalize images
                images_denorm = images * 0.5 + 0.5  # Reverse normalization
                images_denorm = images_denorm.cpu().numpy()
                
                # Get predictions
                # Apply softmax to convert logits to probabilities
                output_probs = torch.softmax(output, dim=1)
                pred = output_probs.argmax(dim=1, keepdim=True)
                pred = pred.cpu().numpy()
                target_np = target.cpu().numpy()
                
                # Debug: Check output distribution
                print(f"Output shape: {output.shape}")
                print(f"Output min: {output.min().item()}, Output max: {output.max().item()}")
                print(f"Output mean: {output.mean().item()}, Output std: {output.std().item()}")
                print(f"Batch predictions: {pred[:5].flatten()}")
                print(f"Batch targets: {target_np[:5]}")
                
                # Create visualization figure
                fig, axes = plt.subplots(2, 5, figsize=(15, 6))
                axes = axes.flatten()
                
                for i in range(min(10, batch_size)):
                    if visualize_count >= visualize_samples:
                        break
                    
                    ax = axes[visualize_count]
                    img = images_denorm[i].transpose((1, 2, 0))  # CHW to HWC
                    ax.imshow(img)
                    ax.set_title(f"Pred: {pred[i][0]}\nTrue: {target_np[i]}")
                    ax.axis('off')
                    
                    visualize_count += 1
                
                # Save visualization
                if args.output_dir:
                    vis_path = os.path.join(args.output_dir, f'visualization_epoch_{epoch}.png')
                    plt.savefig(vis_path, bbox_inches='tight')
                    plt.close()
        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
              .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    
    # Training metrics tracking
    train_losses = []
    val_losses = []
    val_acc1 = []
    val_acc5 = []
    lrs = []
    
    # Early stopping parameters
    early_stopping_patience = 10
    early_stopping_counter = 0
    best_val_acc = 0.0
    
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        
        train_stats = train_one_epoch_no_cuda(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, None, None
        )
        
        lr_scheduler.step(epoch)
        
        val_stats = evaluate_local(data_loader_val, model, device, epoch)
        
        # Track metrics
        train_losses.append(train_stats['loss'])
        val_losses.append(val_stats['loss'])
        val_acc1.append(val_stats['acc1'])
        val_acc5.append(val_stats['acc5'])
        lrs.append(optimizer.param_groups[0]['lr'])
        
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {val_stats['acc1']:.1f}%")
        max_accuracy = max(max_accuracy, val_stats['acc1'])
        print(f'Max accuracy: {max_accuracy:.2f}%')
        
        # Early stopping
        if val_stats['acc1'] > best_val_acc:
            best_val_acc = val_stats['acc1']
            early_stopping_counter = 0
            # Save best model
            if args.output_dir:
                checkpoint_paths = [os.path.join(args.output_dir, 'best_checkpoint.pth')]
                for checkpoint_path in checkpoint_paths:
                    utils.save_on_master({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'epoch': epoch,
                        'args': args,
                        'scaler': loss_scaler.state_dict(),
                    }, checkpoint_path)
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_patience:
                print(f"Early stopping after {epoch} epochs without improvement")
                break
        
        # Save regular checkpoint
        if args.output_dir:
            checkpoint_paths = [os.path.join(args.output_dir, 'checkpoint.pth')]
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                    'scaler': loss_scaler.state_dict(),
                }, checkpoint_path)
        
        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'val_{k}': v for k, v in val_stats.items()},
            'epoch': epoch,
            'n_parameters': n_parameters,
        }
        
        if args.output_dir and utils.is_main_process():
            import json
            with open(os.path.join(args.output_dir, "training_metrics.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")
    
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f"Training time {total_time_str}")
    
    # Generate plots
    if args.output_dir and utils.is_main_process():
        # Plot loss
        plt.figure()
        plt.plot(range(args.start_epoch, args.epochs), train_losses, label='Train Loss')
        plt.plot(range(args.start_epoch, args.epochs), val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.savefig(os.path.join(args.output_dir, 'loss_plot.png'))
        plt.close()
        
        # Plot accuracy
        plt.figure()
        plt.plot(range(args.start_epoch, args.epochs), val_acc1, label='Val Acc@1')
        plt.plot(range(args.start_epoch, args.epochs), val_acc5, label='Val Acc@5')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title('Validation Accuracy')
        plt.legend()
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.savefig(os.path.join(args.output_dir, 'accuracy_plot.png'))
        plt.close()
        
        # Plot learning rate
        plt.figure()
        plt.plot(range(args.start_epoch, args.epochs), lrs, label='Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('LR')
        plt.title('Learning Rate Schedule')
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.savefig(os.path.join(args.output_dir, 'lr_plot.png'))
        plt.close()
        
        # Combined plot
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
        
        ax1.plot(range(args.start_epoch, args.epochs), train_losses, label='Train Loss')
        ax1.plot(range(args.start_epoch, args.epochs), val_losses, label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
        
        ax2.plot(range(args.start_epoch, args.epochs), val_acc1, label='Val Acc@1')
        ax2.plot(range(args.start_epoch, args.epochs), val_acc5, label='Val Acc@5')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Validation Accuracy')
        ax2.legend()
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        
        ax3.plot(range(args.start_epoch, args.epochs), lrs, label='Learning Rate')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('LR')
        ax3.set_title('Learning Rate Schedule')
        ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, 'combined_plot.png'))
        plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('GFNet MedMNIST Finetuning', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    main(args)