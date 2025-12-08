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

# Required for F1 and AUPRC (macro-averaged)
from sklearn.metrics import f1_score, confusion_matrix, average_precision_score
from sklearn.preprocessing import label_binarize


# ==================== Logging System ====================
def init_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    
    log_txt = os.path.join(log_dir, 'training_log.txt')
    log_csv = os.path.join(log_dir, 'results.csv')
    
    # Updated CSV header: UAR, F1, AUPRC
    with open(log_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train_Loss', 'Lx', 'Lu', 'Lambda',
                         'Val_UAR', 'Val_F1', 'Val_AUPRC',
                         'Best_UAR', 'Best_F1', 'Best_AUPRC',
                         'Epoch_Time', 'ABCL_Status', 'Timestamp'])
    
    with open(log_txt, 'w', encoding='utf-8') as f:
        f.write(f"Training Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Command: {' '.join(sys.argv)}\n")
        f.write("="*120 + "\n\n")
    
    return log_txt, log_csv


def log_epoch(log_txt, log_csv, epoch, train_loss, Lx, Lu, lam,
              val_uar, val_f1, val_auprc,
              best_uar, best_f1, best_auprc,
              epoch_time, abcl_status):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open(log_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([epoch+1, f"{train_loss:.4f}", f"{Lx:.4f}", f"{Lu:.4f}",
                         f"{lam:.3f}", f"{val_uar:.2f}", f"{val_f1:.2f}", f"{val_auprc:.2f}",
                         f"{best_uar:.2f}", f"{best_f1:.2f}", f"{best_auprc:.2f}",
                         epoch_time, abcl_status, timestamp])
    
    with open(log_txt, 'a', encoding='utf-8') as f:
        f.write(f"Epoch {epoch+1:3d} | Loss: {train_loss:6.4f} "
                f"| Lx: {Lx:6.4f} | Lu: {Lu:6.4f} | λ: {lam:6.3f} "
                f"| UAR: {val_uar:6.2f}% | F1: {val_f1:6.2f}% | AUPRC: {val_auprc:6.2f}% "
                f"| Best: {best_uar:.2f}/{best_f1:.2f}/{best_auprc:.2f} "
                f"| Time: {epoch_time} | ABCL: {abcl_status}\n")
        if val_uar >= best_uar:
            f.write("                              BEST MODEL SAVED! (by UAR)\n")
        f.write("-" * 120 + "\n")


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


# ==================== ABCL ====================
def abcl_pseudo_label(logits_u_w, logits_u_s, class_freq, epoch, gamma=0.03, temperature=0.5):
    if epoch < 20:
        probs = torch.softmax(logits_u_w / temperature, dim=1)
        probs = probs ** (1 / temperature)
        probs = probs / probs.sum(dim=1, keepdim=True)
        return probs.detach()

    z = F.softmax(logits_u_w / temperature, dim=1)
    z_hat = F.softmax(logits_u_s / temperature, dim=1)
    c_z = torch.argmax(z, dim=1)
    c_hat = torch.argmax(z_hat, dim=1)

    class_freq = class_freq.to(z.device)
    N_z = class_freq[c_z]
    N_hat = class_freq[c_hat]
    k = gamma * (N_z - N_hat) + 0.5
    k = torch.clamp(k, 0.0, 1.0)
    z_blend = (1.0 - k.unsqueeze(1)) * z + k.unsqueeze(1) * z_hat
    
    z_blend = z_blend ** (1 / temperature)
    z_blend = z_blend / z_blend.sum(dim=1, keepdim=True)
    return z_blend.detach()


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


# ==================== Validation: UAR + macro-F1 + macro-AUPRC ====================
def validate(loader, model, num_classes):
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for inputs, targets in loader:
            if torch.cuda.is_available():
                inputs = inputs.cuda()
                targets = targets.cuda()
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.append(predicted.cpu())
            all_targets.append(targets.cpu())
            all_probs.append(probs.cpu())

    all_preds   = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    all_probs   = torch.cat(all_probs).numpy()

    # --- UAR (Unweighted Average Recall) ---
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
    recalls = []
    for c in range(num_classes):
        tp = cm[c, c]
        total_pos = cm[c, :].sum()
        recall = tp / total_pos if total_pos > 0 else 0.0
        recalls.append(recall)
    uar = np.mean(recalls) * 100.0

    # --- Macro F1 ---
    macro_f1 = f1_score(all_targets, all_preds, average='macro') * 100.0

    # --- Macro AUPRC (Area Under Precision-Recall Curve) ---
    try:
        y_bin = label_binarize(all_targets, classes=list(range(num_classes)))
        if num_classes == 2:
            y_bin = y_bin[:, 1:]
        # Compute AUPRC per class and average
        auprc_per_class = []
        for i in range(y_bin.shape[1]):
            if y_bin[:, i].sum() > 0:  # Skip empty classes
                auprc = average_precision_score(y_bin[:, i], all_probs[:, i])
                auprc_per_class.append(auprc)
        macro_auprc = np.mean(auprc_per_class) * 100.0 if auprc_per_class else 0.0
    except:
        macro_auprc = 0.0

    return uar, macro_f1, macro_auprc


# ==================== Train Loop ====================
def train(labeled_loader, unlabeled_loader, model, optimizer, ema_optimizer, criterion,
          epoch, use_cuda, class_freq, args, n_iterations):
    losses = AverageMeter()
    losses_x = AverageMeter()
    losses_u = AverageMeter()

    labeled_iter = iter(labeled_loader)
    unlabeled_iter = iter(unlabeled_loader)
    model.train()

    abcl_status = "OFF (warm-up)" if epoch < 20 else "ON"
    print(f"  Training: {n_iterations} iterations | ABCL: {abcl_status}")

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

        with torch.no_grad():
            logits_u_w = model(inputs_u)
            logits_u_s = model(inputs_u2)
            targets_u = abcl_pseudo_label(logits_u_w, logits_u_s, class_freq, epoch, gamma=args.gamma)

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
    parser = argparse.ArgumentParser(description='MixMatch + ABCL | Metrics: UAR, F1, AUPRC')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--labeled_csv', type=str, required=True)
    parser.add_argument('--unlabeled_csv', type=str, required=True)
    parser.add_argument('--val_csv', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--gamma', type=float, default=0.03)
    parser.add_argument('--out', type=str, default='results_abcl_auprc')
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

    # Loaders
    labeled_loader   = data.DataLoader(labeled_set,   batch_size=args.batch_size, shuffle=True,  num_workers=4, drop_last=True, pin_memory=True)
    unlabeled_loader = data.DataLoader(unlabeled_set, batch_size=args.batch_size, shuffle=True,  num_workers=4, drop_last=True, pin_memory=True)
    val_loader       = data.DataLoader(val_set,       batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    n_iterations = max(len(unlabeled_loader), len(labeled_loader))

    # Class frequencies
    counts = torch.zeros(num_classes)
    for _, y in labeled_loader:
        counts += torch.bincount(y, minlength=num_classes)
    class_freq = counts.cuda() if use_cuda else counts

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

    best_uar = best_f1 = best_auprc = 0.0

    print("\n" + "="*100)
    print("  MIXMATCH + ABCL | METRICS: UAR, macro-F1, macro-AUPRC (Correct for Imbalanced Data)")
    print("="*100 + "\n")

    for epoch in range(args.epochs):
        print(f"\n=== EPOCH {epoch+1}/{args.epochs} ===")
        start_time = datetime.now()

        train_loss, Lx, Lu, lam = train(labeled_loader, unlabeled_loader, model, optimizer, ema_optimizer,
                                        criterion, epoch, use_cuda, class_freq, args, n_iterations)

        val_uar, val_f1, val_auprc = validate(val_loader, ema_model, num_classes)
        epoch_time = str(datetime.now() - start_time).split('.')[0]
        abcl_status = "OFF (warm-up)" if epoch < 20 else "ON"

        log_epoch(log_txt_file, log_csv_file, epoch, train_loss, Lx, Lu, lam,
                  val_uar, val_f1, val_auprc,
                  best_uar, best_f1, best_auprc,
                  epoch_time, abcl_status)

        print(f"Validation → UAR: {val_uar:5.2f}% | F1: {val_f1:5.2f}% | AUPRC: {val_auprc:5.2f}%")

        if val_uar > best_uar:
            best_uar, best_f1, best_auprc = val_uar, val_f1, val_auprc
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'ema_state_dict': ema_model.state_dict(),
                'best_uar': best_uar,
                'best_f1': best_f1,
                'best_auprc': best_auprc
            }, True, checkpoint=args.out)
            print(f"   NEW BEST MODEL! UAR={best_uar:.2f}% | F1={best_f1:.2f}% | AUPRC={best_auprc:.2f}%\n")
        else:
            print(f"   Best → UAR: {best_uar:.2f}% | F1: {best_f1:.2f}% | AUPRC: {best_auprc:.2f}%\n")

    print(f"\nTraining completed! Final Best → UAR: {best_uar:.2f}% | F1: {best_f1:.2f}% | AUPRC: {best_auprc:.2f}%")
    print(f"Results saved in: {args.out}")


if __name__ == '__main__':
    main()