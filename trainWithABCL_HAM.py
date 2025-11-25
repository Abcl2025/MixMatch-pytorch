from __future__ import print_function
import argparse
import os
import shutil
import time
import random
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

# ==================== Dataset ====================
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
        img_name = row.get('image_id', row.get('image', None))
        if img_name is None:
            raise ValueError(f"Image ID not found in row {idx}")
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
def abcl_pseudo_label(logits_u_w, logits_u_s, class_freq, gamma=0.4):
    z = F.softmax(logits_u_w, dim=1)
    z_hat = F.softmax(logits_u_s, dim=1)
    c_z = torch.argmax(z, dim=1)
    c_hat = torch.argmax(z_hat, dim=1)

    class_freq = class_freq.to(z.device)
    N_z = class_freq[c_z]
    N_hat = class_freq[c_hat]
    k = gamma * (N_z - N_hat) + 0.5
    k = torch.clamp(k, 0.0, 1.0)
    z_blend = (1.0 - k.unsqueeze(1)) * z + k.unsqueeze(1) * z_hat
    return z_blend.detach()


# ==================== Utilities ====================
def linear_rampup(current, rampup_length=80):
    return float(np.clip(current, 0.0, rampup_length)) / rampup_length


class SemiLoss(object):
    def __call__(self, outputs_x, targets_x, outputs_u, targets_u, epoch, lambda_u=75):
        Lx = -torch.mean(torch.sum(F.log_softmax(outputs_x, dim=1) * targets_x, dim=1))
        Lu = torch.mean((torch.softmax(outputs_u, dim=1) - targets_u) ** 2)
        return Lx, Lu, lambda_u * linear_rampup(epoch)


class WeightEMA(object):
    def __init__(self, model, ema_model, alpha=0.999):
        self.ema_model = ema_model
        self.alpha = alpha
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        for param, ema_param in zip(self.params, self.ema_params):
            ema_param.copy_(param.data)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in zip(self.params, self.ema_params):
            if param.dtype == torch.float32:
                ema_param.mul_(self.alpha)
                ema_param.add_(param.data * one_minus_alpha)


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


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def save_checkpoint(state, is_best, checkpoint='checkpoint', filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, 'model_best.pth.tar'))


# ==================== Train & Validate ====================
def train(labeled_loader, unlabeled_loader, model, optimizer, ema_optimizer, criterion,
          epoch, use_cuda, class_freq, args, n_iterations):
    losses = AverageMeter()
    losses_x = AverageMeter()
    losses_u = AverageMeter()

    labeled_iter = iter(labeled_loader)
    unlabeled_iter = iter(unlabeled_loader)
    model.train()

    print(f"  Training: {n_iterations} iterations this epoch")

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
            targets_u = abcl_pseudo_label(logits_u_w, logits_u_s, class_freq, gamma=args.gamma)

        all_inputs = torch.cat([inputs_x, inputs_u, inputs_u2], dim=0)
        all_targets = torch.cat([targets_x_onehot, targets_u, targets_u], dim=0)

        l = np.random.beta(0.75, 0.75)
        l = max(l, 1 - l)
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

        Lx, Lu, w = criterion(logits_x, mixed_target[:batch_size], logits_u, mixed_target[batch_size:], epoch)
        loss = Lx + w * Lu

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema_optimizer.step()

        losses.update(loss.item(), inputs_x.size(0))
        losses_x.update(Lx.item(), inputs_x.size(0))
        losses_u.update(Lu.item(), inputs_x.size(0))

        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == n_iterations:
            print(f"  [{batch_idx+1:4d}/{n_iterations}]  "
                  f"Loss: {losses.avg:.4f}  Lx: {losses_x.avg:.4f}  Lu: {losses_u.avg:.4f}  λ: {w:.2f}")

    return losses.avg


def validate(loader, model):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            if torch.cuda.is_available():
                inputs, targets = inputs.cuda(), targets.cuda()
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100. * correct / total


# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(description='MixMatch + ABCL on HAM10000')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--labeled_csv', type=str, required=True)
    parser.add_argument('--unlabeled_csv', type=str, required=True)
    parser.add_argument('--val_csv', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--gamma', type=float, default=0.4)
    parser.add_argument('--out', type=str, default='results_ham_abcl')
    parser.add_argument('--gpu', type=str, default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    use_cuda = torch.cuda.is_available()

    # Transforms
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])

    # Datasets & Loaders
    labeled_set = HAM10000Dataset(args.labeled_csv, args.data_root, transform=train_tf)
    unlabeled_set = HAM10000Dataset(args.unlabeled_csv, args.data_root, transform=TransformTwice(train_tf))
    val_set = HAM10000Dataset(args.val_csv, args.data_root, transform=val_tf)

    global num_classes
    num_classes = labeled_set.num_classes
    print(f"Detected {num_classes} classes")

    labeled_loader   = data.DataLoader(labeled_set,   batch_size=args.batch_size, shuffle=True,  num_workers=4, drop_last=True, pin_memory=True)
    unlabeled_loader = data.DataLoader(unlabeled_set, batch_size=args.batch_size, shuffle=True,  num_workers=4, drop_last=True, pin_memory=True)
    val_loader       = data.DataLoader(val_set,       batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Dynamic iterations per epoch
    n_iterations = max(len(unlabeled_loader), len(labeled_loader))
    print(f"Training iterations per epoch: {n_iterations}")

    # Class frequencies from labeled set
    counts = torch.zeros(num_classes)
    for _, y in labeled_loader:
        counts += torch.bincount(y, minlength=num_classes)
    class_freq = counts.cuda() if use_cuda else counts

    # Models (both ResNet-18)
    model = resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    ema_model = resnet18(pretrained=True)
    ema_model.fc = nn.Linear(ema_model.fc.in_features, num_classes)

    if use_cuda:
        model = model.cuda()
        ema_model = ema_model.cuda()
        for p in ema_model.parameters():
            p.detach_()

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    ema_optimizer = WeightEMA(model, ema_model)
    criterion = SemiLoss()

    os.makedirs(args.out, exist_ok=True)
    best_acc = 0

    print("\n" + "="*60)
    print("       STARTING TRAINING - MixMatch + ABCL on HAM10000")
    print("="*60 + "\n")

    for epoch in range(args.epochs):
        print(f"\n=== EPOCH {epoch+1}/{args.epochs} ===")
        train_loss = train(labeled_loader, unlabeled_loader, model, optimizer, ema_optimizer,
                           criterion, epoch, use_cuda, class_freq, args, n_iterations)

        val_acc = validate(val_loader, ema_model)
        print(f"\n→ Validation Accuracy: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'ema_state_dict': ema_model.state_dict(),
                'best_acc': best_acc,
            }, True, checkpoint=args.out)

        print(f"   Best Acc so far: {best_acc:.2f}%\n")

    print(f"\nTraining completed! Final Best Accuracy: {best_acc:.2f}%")
    print(f"Results saved in: {args.out}")


if __name__ == '__main__':
    main()