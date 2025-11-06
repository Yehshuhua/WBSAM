import os
import time
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import math

from box import Box
from mmdet.datasets.wbdataset import load_train_datasets, load_val_dataset
from modules.build_wbsam import WBSAM
from tools import AverageMeter,calc_iou
from configs.config import cfg

from lightning.fabric.fabric import _FabricOptimizer
from lightning.fabric.loggers import TensorBoardLogger
import lightning as L
import segmentation_models_pytorch as smp


def validate(fabric: L.Fabric, model: WBSAM, val_dataloader: DataLoader, epoch: int = 0):
    model.eval()
    ious = AverageMeter()
    f1_scores = AverageMeter()

    with torch.no_grad():
        for iter, data in enumerate(val_dataloader):
            images = data["images"]
            gt_masks = data["masks"]
            point_coords = data["point_coords"]
            point_labels = data["point_labels"]
            bboxes = data["bboxes"]
            real_masks = data["real_masks"]
            num_images = images.shape[0]
            pred_masks, _ = model(images, gt_masks, point_coords, point_labels, bboxes)
            
            for pred_mask, real_mask in zip(pred_masks, real_masks):
                batch_stats = smp.metrics.get_stats(
                    pred_mask,
                    real_mask.int(),
                    mode='binary',
                    threshold=0.5,
                )
                batch_iou = smp.metrics.iou_score(*batch_stats, reduction="micro-imagewise")
                batch_f1 = smp.metrics.f1_score(*batch_stats, reduction="micro-imagewise")
                ious.update(batch_iou, num_images)
                f1_scores.update(batch_f1, num_images)
                
            if iter % cfg.eval_interval == 0:  
                fabric.print(
                    f'Val: [{epoch}] - [{iter}/{len(val_dataloader)}]: Mean IoU: [{ious.avg:.4f}] -- Mean F1: [{f1_scores.avg:.4f}]'
                )

    fabric.print(f'Validation [{epoch}]: Mean IoU: [{ious.avg:.4f}] -- Mean F1: [{f1_scores.avg:.4f}]')
    
    model.train()
    return {
        'iou': ious.avg,
        'f1': f1_scores.avg
    }


def configure_opt(cfg: Box, model: WBSAM):
    def lr_lambda(step):
        if step < cfg.opt.warmup_steps:
            return step / cfg.opt.warmup_steps
        else:
            return 0.5 * (1 + math.cos(math.pi * (step - cfg.opt.warmup_steps) / (cfg.opt.total_steps - cfg.opt.warmup_steps)))
    
    optimizer = torch.optim.AdamW(
        model.model.parameters(),
        lr=cfg.opt.learning_rate,
        weight_decay=cfg.opt.weight_decay,
        betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler

def train_sam(
    cfg: Box,
    fabric: L.Fabric,
    model: WBSAM,
    optimizer: _FabricOptimizer,
    scheduler: _FabricOptimizer,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
):
    """The SAM training loop."""
    
    tb_logger = fabric.loggers[0]
    
    if fabric.global_rank == 0:
        fabric.print("\n=== train config ===")
        for key, value in cfg.items():
            fabric.print(f"{key}: {value}")
        fabric.print("==============\n")

    focal_loss = smp.losses.FocalLoss(mode='binary')
    dice_loss = smp.losses.DiceLoss(mode='binary')
    bce_loss = smp.losses.SoftBCEWithLogitsLoss()

    start_epoch = 1
    if cfg.resume:
        map_location = 'cuda:%d' % fabric.global_rank
        checkpoint = torch.load(cfg.resume, map_location={'cuda:0': map_location})
        start_epoch = checkpoint['epoch']
        network = checkpoint['network']
        opt = checkpoint['optimizer']
        sche = checkpoint['scheduler']
        model.model.load_state_dict(network)
        optimizer.load_state_dict(opt)
        scheduler.load_state_dict(sche)
        fabric.print(f"resume from:{cfg.resume}")
    
    best_iou = 0.0
    best_f1 = 0.0
    
    for epoch in range(start_epoch, cfg.num_epochs):
        batch_time = AverageMeter()
        data_time = AverageMeter()
        focal_losses = AverageMeter()
        dice_losses = AverageMeter()
        bce_losses = AverageMeter()
        iou_losses = AverageMeter()
        total_losses = AverageMeter()
        end = time.time()
        
        if epoch % cfg.save_interval == 0:
            fabric.print(f"Saving checkpoint to {cfg.out_dir}")
            state_dict = model.model.state_dict()
            checkpoint = {
                'epoch' : epoch,
                'network' : state_dict,
                'optimizer' : optimizer.state_dict(),
                'scheduler' : scheduler.state_dict()
            }
            if fabric.global_rank == 0:
                torch.save(checkpoint, os.path.join(cfg.out_dir, f"checkpoint-epoch{epoch:03d}.pth"))

        pbar = tqdm(
            train_dataloader,
            desc=f'Epoch [{epoch}/{cfg.num_epochs}]',
            disable=fabric.global_rank != 0  
        )
        
        for iter, data in enumerate(pbar):  
            data_time.update(time.time() - end)
            images = data["images"]
            gt_masks = data["masks"]
            point_coords = data["point_coords"]
            point_labels = data["point_labels"]
            bboxes = data["bboxes"]
            real_masks = data["real_masks"]
            batch_size = images.shape[0]
            pred_masks, iou_predictions = model(images,gt_masks, point_coords, point_labels, bboxes)
            num_masks = sum(len(pred_mask) for pred_mask in pred_masks)
            loss_focal = torch.tensor(0., device=fabric.device)
            loss_dice = torch.tensor(0., device=fabric.device)
            loss_bce = torch.tensor(0., device=fabric.device)
            loss_iou = torch.tensor(0., device=fabric.device)

            for pred_mask, real_mask, iou_prediction in zip(pred_masks, real_masks, iou_predictions):
                batch_iou = calc_iou(pred_mask, real_mask)
                loss_focal += focal_loss(pred_mask, real_mask)
                loss_dice += dice_loss(pred_mask, real_mask)
                loss_iou += F.mse_loss(iou_prediction, batch_iou, reduction='sum') / num_masks
                loss_bce += bce_loss(pred_mask, real_mask)

            loss_total = 0.5 * loss_focal + 2.0 * loss_dice + 0.5 * loss_iou + 0.5 * loss_bce
            optimizer.zero_grad()
            fabric.backward(loss_total)
            optimizer.step()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scheduler.step()
            batch_time.update(time.time() - end)
            end = time.time()

            focal_losses.update(loss_focal.item(), batch_size)
            dice_losses.update(loss_dice.item(), batch_size)
            bce_losses.update(loss_bce.item(), batch_size)
            iou_losses.update(loss_iou.item(), batch_size)
            total_losses.update(loss_total.item(), batch_size)

            if fabric.global_rank == 0:
                pbar.set_postfix({
                    'focal': f'{focal_losses.val:.4f}',
                    'dice': f'{dice_losses.val:.4f}',
                    'bce': f'{bce_losses.val:.4f}',
                    'iou': f'{iou_losses.val:.4f}',
                    'total': f'{total_losses.val:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.6f}'
                })

            if iter % cfg.get('log_interval', 10) == 0:
                current_step = epoch * len(train_dataloader) + iter
                tb_logger.experiment.add_scalar('train/focal_loss', focal_losses.val, current_step)
                tb_logger.experiment.add_scalar('train/dice_loss', dice_losses.val, current_step)
                tb_logger.experiment.add_scalar('train/bce_loss', bce_losses.val, current_step)
                tb_logger.experiment.add_scalar('train/iou_loss', iou_losses.val, current_step)
                tb_logger.experiment.add_scalar('train/total_loss', total_losses.val, current_step)
                tb_logger.experiment.add_scalar('train/learning_rate', scheduler.get_last_lr()[0], current_step)

        fabric.print(
            f'Epoch {epoch} Summary:'
            f' | Avg Focal Loss: {focal_losses.avg:.4f}'
            f' | Avg Dice Loss: {dice_losses.avg:.4f}'
            f' | Avg BCE Loss: {bce_losses.avg:.4f}'
            f' | Avg IoU Loss: {iou_losses.avg:.4f}'
            f' | Avg Total Loss: {total_losses.avg:.4f}'
        )

        tb_logger.experiment.add_scalar('train/focal_loss', focal_losses.avg, epoch)
        tb_logger.experiment.add_scalar('train/dice_loss', dice_losses.avg, epoch)
        tb_logger.experiment.add_scalar('train/bce_loss', bce_losses.avg, epoch)
        tb_logger.experiment.add_scalar('train/iou_loss', iou_losses.avg, epoch)
        tb_logger.experiment.add_scalar('train/total_loss', total_losses.avg, epoch)

        if val_dataloader is not None:
            val_metrics = validate(fabric, model, val_dataloader, epoch)

            tb_logger.experiment.add_scalar('val/iou', val_metrics['iou'], epoch)
            tb_logger.experiment.add_scalar('val/f1', val_metrics['f1'], epoch)
            
            if val_metrics['iou'] > best_iou:
                best_iou = val_metrics['iou']
                if fabric.global_rank == 0:
                    best_checkpoint = {
                        'epoch': epoch,
                        'network': model.model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'best_iou': best_iou,
                        'best_f1': val_metrics['f1']
                    }
                    torch.save(
                        best_checkpoint,
                        os.path.join(cfg.out_dir, "best_iou_model.pth")
                    )
                    fabric.print(f"save best IoU model: IoU={best_iou:.4f}, F1={val_metrics['f1']:.4f}")
            
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                if fabric.global_rank == 0:
                    best_checkpoint = {
                        'epoch': epoch,
                        'network': model.model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'best_iou': val_metrics['iou'],
                        'best_f1': best_f1
                    }
                    torch.save(
                        best_checkpoint,
                        os.path.join(cfg.out_dir, "best_f1_model.pth")
                    )
                    fabric.print(f"save best F1 model: F1={best_f1:.4f}, IoU={val_metrics['iou']:.4f}")
        torch.cuda.empty_cache()


    if fabric.global_rank == 0:
        final_checkpoint = {
            'epoch': cfg.num_epochs,
            'network': model.model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
        }
        torch.save(
            final_checkpoint,
            os.path.join(cfg.out_dir, f"final_model_epoch{cfg.num_epochs:03d}.pth")
        )
    
    return model

def main(cfg: Box) -> None:

    current_time = time.strftime('%Y%m%d_%H%M')
    log_file = os.path.join(cfg.out_dir, f'train_{current_time}.log')    
    sys.stdout = open(log_file, 'w', encoding='utf-8')
    
    fabric = L.Fabric(accelerator="auto",
                      devices=cfg.num_devices,
                      strategy="auto",
                      loggers=[TensorBoardLogger(cfg.out_dir, name="WB-SAM")])
    fabric.launch()
    fabric.seed_everything(1337 + fabric.global_rank)

    if fabric.global_rank == 0:
        os.makedirs(cfg.out_dir, exist_ok=True)

    with fabric.device:
        model = WBSAM(cfg)
        model.setup()

    train_data = load_train_datasets(cfg)
    train_data = fabric._setup_dataloader(train_data)
    val_data = load_val_dataset(cfg)
    val_data = fabric._setup_dataloader(val_data)

    optimizer, scheduler = configure_opt(cfg, model)
    model, optimizer = fabric.setup(model, optimizer)

    fabric.print(f"Starting training with {cfg.num_devices} devices")


    #dataset = WTDataset(cfg)    
    #for idx in range(10):  
    #    dataset.visualize_sample(idx)
    
    train_sam(cfg, fabric, model, optimizer, scheduler, train_data, val_data)
    

if __name__ == "__main__":
    main(cfg)
