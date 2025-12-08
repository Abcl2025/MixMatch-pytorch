from __future__ import print_function
import argparse
import os
import shutil
import sys
import csv
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torch.nn.functional as F
from torchvision.models import resnet18


# ==================== Logging System ====================
def init_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    
    log_txt = os.path.join(log_dir, 'training_log.txt')
    log_csv = os.path.join(log_dir, 'results.csv')
    
    # CSV header (Updated with F1 and AUPRC)
    with open(log_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train_Loss', 'Lx', 'Lu', 'Lambda', 
                         'Val_UAR', 'Val_F1', 'Val_AUPRC', 'Best_UAR', 'Epoch_Time', 'Note', 'Timestamp'])
    
    # TXT header
    with open(log_txt, 'w', encoding='utf-8') as f:
        f.write(f"Training Started (NO ABCL - BASELINE): {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Command: {' '.join(sys.argv)}\n")
        f.write("="*100 + "\n\n")
    
    return log_txt, log_csv


def log_epoch(log_txt, log_csv, epoch, train_loss, Lx, Lu, lam, val_uar, val_f1, val_auprc, best_uar, epoch_time):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open(log_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([epoch+1, f"{train_loss:.4f}", f"{Lx:.4f}", f"{Lu:.4f}", 
                         f"{lam:.3f}", f"{val_uar:.2f}", f"{val_f1:.2f}", f"{val_auprc:.2f}", 
                         f"{best_uar:.2f}", epoch_time, "NO_ABCL", timestamp])
    
    with open(log_txt, 'a', encoding='utf-8') as f:
        f.write(f"Epoch {epoch+1:3d} | Loss: {train_loss:6.4f} "
                f"| Lx: {Lx:6.4f} | Lu: {Lu:6.4f} | λ: {lam:6.3f} "
                f"| Val UAR: {val_uar:6.2f}% | Val F1: {val_f1:6.2f}% | Val AUPRC: {val_auprc:6.2f}% "
                f"| Best UAR: {best_uar:6.2f}% "
                f"| Time: {epoch_time} | NO ABCL\n")
        if val_uar >= best_uar:
            f.write("                              BEST MODEL SAVED!\n")
        f.write("-" * 100 + "\n")


# ==================== Dataset & Transforms ====================
class HAM10000Dataset(data.Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

        if self.df['label'].dtype == 'object':
            unique_labels = sorted(self.df['label'].unique())
            self.label2idx = {label: idx for idx, label in enumerate(unique_labels)}
            self.df['label_idx'] = self.df['label'].map(self.label2idx)
        else:
            self.label2idx = None

        self.num_classes = len(self.df['label'].unique())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row.get('image_id', row.get('image'))
        img_path = os.path.join(self.img_dir, img_name + '.jpg')
        image = Image.open(img_path).convert('RGB')
        label = self.label2idx[row['label']] if self.label2idx is not None else int(row['label'])
        if self.transform:
            image = self.transform(image)
        return image, label


class TransformTwice:
    def __init__(self, transform):
        self.transform = transform
    def __call__(self, x):
        return self.transform(x), self.transform(x)


# ==================== Standard Sharpening (No ABCL) ====================
def standard_pseudo_label(logits_u_w, temperature=0.5):
    probs = torch.softmax(logits_u_w / temperature, dim=1)
    probs = probs ** (1 / temperature)
    probs = probs / probs.sum(dim=1, keepdim=True)
    return probs.detach()


# ==================== Validation with UAR, Macro F1, Macro AUPRC ====================
def validate(loader, model, num_classes):
    model.eval()
    all_probs = []  # New: Collect probabilities for AUPRC
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:
            if torch.cuda.is_available():
                inputs = inputs.cuda()
                targets = targets.cuda()
            outputs = model(inputs)
            all_probs.append(F.softmax(outputs, dim=1).cpu())  # Softmax probs
            all_targets.append(targets.cpu())
    
    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_targets = torch.cat(all_targets).numpy()
    
    # Predictions for confusion matrix
    preds = np.argmax(all_probs, axis=1)
    
    # Confusion matrix
    cm = np.zeros((num_classes, num_classes))
    for t, p in zip(all_targets, preds):
        cm[t, p] += 1
    
    # UAR (Macro Recall)
    recalls = np.diag(cm) / np.sum(cm, axis=1).clip(min=1e-6)
    uar = np.mean(recalls)
    
    # Macro F1
    precisions = np.diag(cm) / np.sum(cm, axis=0).clip(min=1e-6)
    f1s = 2 * precisions * recalls / (precisions + recalls).clip(min=1e-6)
    macro_f1 = np.mean(f1s)
    
    # Macro AUPRC (Manual implementation per class)
    def compute_auprc(y_true, y_score):
        if np.sum(y_true) == 0:
            return 0.0
        desc_idx = np.argsort(y_score)[::-1]
        y_true = y_true[desc_idx]
        y_score = y_score[desc_idx]
        distinct = np.unique(y_score, return_index=True)[1]
        threshold_idxs = np.sort(np.concatenate([distinct, [len(y_score) - 1]]))
        tps = np.cumsum(y_true)[threshold_idxs]
        n_above = threshold_idxs + 1
        fps = n_above - tps
        precisions = tps / n_above.clip(min=1e-6)
        recalls = tps / np.sum(y_true)
        recalls_with_zero = np.r_[0, recalls]
        auprc = np.sum(np.diff(recalls_with_zero) * precisions)
        return auprc
    
    auprcs = []
    for c in range(num_classes):
        y_true = (all_targets == c).astype(float)
        y_score = all_probs[:, c]
        auprcs.append(compute_auprc(y_true, y_score))
    
    macro_auprc = np.mean(auprcs)
    
    return uar * 100, macro_f1 * 100, macro_auprc * 100  # As percentages


# ==================== Utilities ====================
def linear_rampup(current, rampup_length=16):
    return float(np.clip(current, 0.0, rampup_length)) / rampup_length


class SemiLoss(object):
    def __call__(self, outputs_x, targets_x, outputs_u, targets_u, epoch, lambda_u=75):
        Lx = -torch.mean(torch.sum(F.log_softmax(outputs_x, dim=1) * targets_x, dim=1))
        Lu = torch.mean((torch.softmax(outputs_u, dim=1) - targets_u) ** 2)
        lam = lambda_u * linear_rampup(epoch, rampup_length=16)
        return Lx, Lu, lam


class WeightEMA(object):
    def __init__(self, model, ema_model, alpha=0.999):
        self.ema_model = ema_model
        self.alpha = alpha
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        for p, ep in zip(self.params, self.ema_params):
            ep.copy_(p.data)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for p, ep in zip(self.params, self.ema_params):
            if p.dtype == torch.float32:
                ep.mul_(self.alpha).add_(p.data * one_minus_alpha)


def interleave_offsets(batch, nu):
    groups = [batch // (nu + 1)] * (nu + 1)
    for x in range(batch - sum(groups)):
        groups[-x - 1] += 1
    offsets = [0]
    for g in groups:
        offsets.append(offsets[-1] + g)
    return offsets


def interleave(xy, batch):
    nu = len(xy) - 1
    offsets = interleave_offsets(batch, nu)
    xy = [[v[offsets[p]:offsets[p + 1]] for p in range(nu + 1)] for v in xy]
    for i in range(1, nu + 1):
        xy[0][i], xy[i][i] = xy[i][i], xy[0][i]
    return [torch.cat(v, dim=0) for v in xy]


class AverageMeter(object):
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, is_best, checkpoint='checkpoint'):
    os.makedirs(checkpoint, exist_ok=True)
    torch.save(state, os.path.join(checkpoint, 'checkpoint.pth.tar'))
    if is_best:
        shutil.copyfile(os.path.join(checkpoint, 'checkpoint.pth.tar'),
                        os.path.join(checkpoint, 'model_best.pth.tar'))


# ==================== Training Loop (No ABCL) ====================
def train(labeled_loader, unlabeled_loader, model, optimizer, ema_optimizer, criterion,
          epoch, use_cuda, args, n_iterations):
    losses = AverageMeter()
    losses_x = AverageMeter()
    losses_u = AverageMeter()

    labeled_iter = iter(labeled_loader)
    unlabeled_iter = iter(unlabeled_loader)
    model.train()

    print(f"  Training: {n_iterations} iterations | NO ABCL (Standard Sharpening)")

    for batch_idx in range(n_iterations):
        try:
            inputs_x, targets_x = next(labeled_iter)
        except StopIteration:
            labeled_iter = iter(labeled_loader)
            inputs_x, targets_x = next(labeled_iter)

        try:
            (inputs_u, inputs_u2), _ = next(unlabeled_iter)
        except StopIteration:
            unlabeled_iter = iter(unlabeled_loader)
            (inputs_u, inputs_u2), _ = next(unlabeled_iter)

        batch_size = inputs_x.size(0)
        targets_x_onehot = torch.zeros(batch_size, num_classes).scatter_(1, targets_x.view(-1, 1), 1)

        if use_cuda:
            inputs_x, targets_x_onehot = inputs_x.cuda(), targets_x_onehot.cuda()
            inputs_u, inputs_u2 = inputs_u.cuda(), inputs_u2.cuda()

        # Standard sharpening (no frequency-aware blending)
        with torch.no_grad():
            logits_u_w = model(inputs_u)
            targets_u = standard_pseudo_label(logits_u_w, temperature=0.5)

        all_inputs = torch.cat([inputs_x, inputs_u, inputs_u2], dim=0)
        all_targets = torch.cat([targets_x_onehot, targets_u, targets_u], dim=0)

        l = max(np.random.beta(0.75, 0.75), 1 - np.random.beta(0.75, 0.75))
        idx = torch.randperm(all_inputs.size(0))
        input_a, input_b = all_inputs, all_inputs[idx]
        target_a, target_b = all_targets, all_targets[idx]

        mixed_input = l * input_a + (1 - l) * input_b
        mixed_target = l * target_a + (1 - l) * target_b

        mixed_input = list(torch.split(mixed_input, batch_size))
        mixed_input = interleave(mixed_input, batch_size)

        logits = [model(mixed_input[0])]
        for inp in mixed_input[1:]:
            logits.append(model(inp))
        logits = interleave(logits, batch_size)

        logits_x = logits[0]
        logits_u = torch.cat(logits[1:], dim=0)

        Lx, Lu, lam = criterion(logits_x, mixed_target[:batch_size], logits_u, mixed_target[batch_size:], epoch)
        loss = Lx + lam * Lu

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema_optimizer.step()

        losses.update(loss.item(), inputs_x.size(0))
        losses_x.update(Lx.item(), inputs_x.size(0))
        losses_u.update(Lu.item(), inputs_x.size(0))

        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == n_iterations:
            print(f"  [{batch_idx+1:4d}/{n_iterations}] Loss: {losses.avg:.4f} Lx: {losses_x.avg:.4f} Lu: {losses_u.avg:.4f} λ: {lam:.3f}")

    return losses.avg, losses_x.avg, losses_u.avg, lam


# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(description='MixMatch Baseline (NO ABCL) - UAR Logging')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--labeled_csv', type=str, required=True)
    parser.add_argument('--unlabeled_csv', type=str, required=True)
    parser.add_argument('--val_csv', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--out', type=str, default='results_ham10000_baseline_no_abcl')
    parser.add_argument('--gpu', type=str, default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    use_cuda = torch.cuda.is_available()

    log_txt_file, log_csv_file = init_logging(args.out)

    # Transforms
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])

    # Datasets
    labeled_set = HAM10000Dataset(args.labeled_csv, args.data_root, transform=train_tf)
    unlabeled_set = HAM10000Dataset(args.unlabeled_csv, args.data_root, transform=TransformTwice(train_tf))
    val_set = HAM10000Dataset(args.val_csv, args.data_root, transform=val_tf)

    global num_classes
    num_classes = labeled_set.num_classes

    with open(log_txt_file, 'a', encoding='utf-8') as f:
        f.write(f"Labeled: {len(labeled_set)} | Unlabeled: {len(unlabeled_set)} | Val: {len(val_set)}\n")
        f.write(f"Classes: {num_classes} | Batch size: {args.batch_size} | LR: {args.lr} | NO ABCL\n\n")

    print(f"Detected {num_classes} classes | Saving to: {args.out}")

    labeled_loader   = data.DataLoader(labeled_set,   batch_size=args.batch_size, shuffle=True,  num_workers=4, drop_last=True, pin_memory=True)
    unlabeled_loader = data.DataLoader(unlabeled_set, batch_size=args.batch_size, shuffle=True,  num_workers=4, drop_last=True, pin_memory=True)
    val_loader       = data.DataLoader(val_set,       batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    n_iterations = max(len(unlabeled_loader), len(labeled_loader))

    # Models
    model = resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    ema_model = resnet18(pretrained=True)
    ema_model.fc = nn.Linear(ema_model.fc.in_features, num_classes)
    if use_cuda:
        model.cuda()
        ema_model.cuda()

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    ema_optimizer = WeightEMA(model, ema_model)
    criterion = SemiLoss()

    best_uar = 0
    print("\n" + "="*80)
    print("  MIXMATCH BASELINE (NO ABCL) - UAR EVALUATION")
    print("="*80 + "\n")

    for epoch in range(args.epochs):
        print(f"\n=== EPOCH {epoch+1}/{args.epochs} ===")
        start_time = datetime.now()

        train_loss, Lx, Lu, lam = train(labeled_loader, unlabeled_loader, model, optimizer, ema_optimizer,
                                        criterion, epoch, use_cuda, args, n_iterations)

        val_uar, val_f1, val_auprc = validate(val_loader, ema_model, num_classes)  # Updated return
        epoch_time = str(datetime.now() - start_time).split('.')[0]

        log_epoch(log_txt_file, log_csv_file, epoch, train_loss, Lx, Lu, lam, val_uar, val_f1, val_auprc, best_uar, epoch_time)

        print(f"Validation UAR: {val_uar:.2f}% | F1: {val_f1:.2f}% | AUPRC: {val_auprc:.2f}%")
        if val_uar > best_uar:
            best_uar = val_uar
            save_checkpoint({'epoch': epoch + 1, 'state_dict': model.state_dict(),
                             'ema_state_dict': ema_model.state_dict(), 'best_uar': best_uar},
                            True, checkpoint=args.out)
            print(f"   BEST MODEL SAVED! Best UAR: {best_uar:.2f}%\n")
        else:
            print(f"   Best UAR so far: {best_uar:.2f}%\n")

    print(f"\nBaseline training completed! Final Best UAR: {best_uar:.2f}%")
    print(f"Logs and models saved in: {args.out}")


if __name__ == '__main__':
    main()