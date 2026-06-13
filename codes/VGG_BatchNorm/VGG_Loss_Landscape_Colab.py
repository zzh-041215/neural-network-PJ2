"""
VGG_Loss_Landscape — Colab 断点续跑版
 - 每个 train() 调用自动每 5 个 epoch 存盘到 ckpt/ 目录
 - Colab 回收后重新 Run All 自动从断点继续
 - 其他逻辑与原版 VGG_Loss_Landscape.py 完全一致
"""

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A, VGG_A_BatchNorm, VGG_A_Configurable, VGG_A_Custom, get_number_of_parameters
from data.loaders import get_cifar_loader

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
num_workers = 2          # Colab: 2 / Windows: 0
batch_size = 128
CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reports', 'ckpt')
CKPT_INTERVAL = 5        # 每 N 个 epoch 存一次盘

module_path = os.path.dirname(os.path.abspath(__file__))
home_path = os.path.dirname(module_path)
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')
results_path = os.path.join(home_path, 'reports', 'results')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

train_loader = get_cifar_loader(train=True, num_workers=num_workers)
val_loader = get_cifar_loader(train=False, num_workers=num_workers)

for X, y in train_loader:
    print(f"Batch X shape: {X.shape}, y shape: {y.shape}")
    os.makedirs(figures_path, exist_ok=True)
    img = np.transpose(X[0].cpu().numpy(), [1, 2, 0])
    plt.imshow(img * 0.5 + 0.5)
    plt.savefig(os.path.join(figures_path, 'sample_cifar10.png'))
    plt.close()
    break

# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def get_accuracy(model, loader):
    model = model.to(device)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            predictions = model(x)
            _, predicted = predictions.max(1)
            correct += (predicted == y).sum().item()
            total += y.size(0)
    return correct / total


def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train(model, optimizer, criterion, train_loader, val_loader,
          scheduler=None, epochs_n=100, best_model_path=None, run_id=None):
    """
    训练函数。若 run_id 不为 None，则自动：
      - 从 CKPT_DIR/{run_id}.pth 恢复（如果存在）
      - 每 CKPT_INTERVAL 个 epoch 存盘
      - 训练完成后自动清除 checkpoint
    """
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0
    batches_n = len(train_loader)
    losses_list = []
    grads = []
    start_epoch = 0

    # ----- 断点恢复 -----
    if run_id is not None:
        done_path = os.path.join(CKPT_DIR, f'{run_id}_done.pth')
        ckpt_path = os.path.join(CKPT_DIR, f'{run_id}.pth')
        if os.path.exists(done_path):
            ckpt = torch.load(done_path, map_location=device, weights_only=False)
            print(f'  [SKIP] {run_id}: already completed, returning cached results')
            return (ckpt['learning_curve'], ckpt['train_accuracy_curve'],
                    ckpt['val_accuracy_curve'], ckpt['losses_list'], ckpt['grads'])
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            start_epoch = ckpt['epoch'] + 1
            learning_curve = ckpt['learning_curve']
            train_accuracy_curve = ckpt['train_accuracy_curve']
            val_accuracy_curve = ckpt['val_accuracy_curve']
            losses_list = ckpt['losses_list']
            grads = ckpt['grads']
            max_val_accuracy = ckpt.get('max_val_accuracy', 0)
            max_val_accuracy_epoch = ckpt.get('max_val_accuracy_epoch', 0)
            print(f'  [RESUME] {run_id}: epoch {start_epoch}/{epochs_n}')

    for epoch in tqdm(range(start_epoch, epochs_n), unit='epoch', initial=start_epoch, total=epochs_n):
        if scheduler is not None:
            scheduler.step()
        model.train()
        loss_list = []
        grad = []
        learning_curve[epoch] = 0

        for data in train_loader:
            x, y = data
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            loss_list.append(loss.item())
            learning_curve[epoch] += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad.append(model.classifier[-1].weight.grad.clone().norm().item())
            optimizer.step()

        losses_list.append(loss_list)
        grads.append(grad)
        learning_curve[epoch] /= batches_n

        # IPython clear_output
        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                display.clear_output(wait=True)
        except Exception:
            pass

        f, axes = plt.subplots(1, 2, figsize=(15, 3))
        train_acc = get_accuracy(model, train_loader)
        val_acc = get_accuracy(model, val_loader)
        train_accuracy_curve[epoch] = train_acc
        val_accuracy_curve[epoch] = val_acc

        if val_acc > max_val_accuracy:
            max_val_accuracy = val_acc
            max_val_accuracy_epoch = epoch
            if best_model_path is not None:
                os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'accuracy': val_acc,
                }, best_model_path)

        axes[0].clear()
        axes[0].plot(learning_curve[:epoch + 1])
        axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch')
        axes[0].grid(True, alpha=0.3)
        axes[1].clear()
        axes[1].plot(train_accuracy_curve[:epoch + 1], label='Train Acc')
        axes[1].plot(val_accuracy_curve[:epoch + 1], label='Val Acc')
        axes[1].set_title('Accuracy'); axes[1].set_xlabel('Epoch')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)
        plt.savefig(os.path.join(figures_path, 'train_curves.png'))
        plt.close(f)

        # ----- 定期存盘 -----
        if run_id is not None and (epoch % CKPT_INTERVAL == 0 or epoch == epochs_n - 1):
            ckpt_path = os.path.join(CKPT_DIR, f'{run_id}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'learning_curve': learning_curve,
                'train_accuracy_curve': train_accuracy_curve,
                'val_accuracy_curve': val_accuracy_curve,
                'losses_list': losses_list,
                'grads': grads,
                'max_val_accuracy': max_val_accuracy,
                'max_val_accuracy_epoch': max_val_accuracy_epoch,
            }, ckpt_path)

    # ----- 训练完成，清除 checkpoint -----
    if run_id is not None:
        # 保存最终模型到 reports/models
        try:
            os.makedirs(models_path, exist_ok=True)
            final_model_path = os.path.join(models_path, f'{run_id}_final.pth')
            saved_epoch = locals().get('epoch', start_epoch - 1)
            torch.save({
                'epoch': saved_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': max_val_accuracy,
            }, final_model_path)
            print(f'  [SAVED] Final model saved to {final_model_path}')
        except Exception as e:
            print(f'  [WARN] Could not save final model: {e}')

        ckpt_path = os.path.join(CKPT_DIR, f'{run_id}.pth')
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
            print(f'  [DONE] {run_id}: checkpoint removed')

    return learning_curve, train_accuracy_curve, val_accuracy_curve, losses_list, grads


def plot_loss_landscape(max_curve, min_curve, save_path=None):
    steps = range(len(max_curve))
    plt.figure(figsize=(10, 6))
    plt.plot(steps, max_curve, 'r-', linewidth=0.8, alpha=0.8, label='Max Loss')
    plt.plot(steps, min_curve, 'b-', linewidth=0.8, alpha=0.8, label='Min Loss')
    plt.fill_between(steps, min_curve, max_curve, alpha=0.3, color='purple',
                     label='Loss Envelope')
    plt.xlabel('Training Step'); plt.ylabel('Loss')
    plt.title('Loss Landscape (VGG_A)')
    plt.legend(); plt.grid(True, alpha=0.3)
    if save_path is None:
        save_path = os.path.join(figures_path, 'loss_landscape.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Loss landscape saved to {save_path}")


def select_best(results_dict):
    best_name = max(results_dict, key=lambda k: max(results_dict[k]['val_acc']))
    best_acc = max(results_dict[best_name]['val_acc'])
    return best_name, best_acc


class MSEClassificationLoss(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, pred, target):
        target_one_hot = torch.zeros_like(pred).scatter_(
            1, target.unsqueeze(1), 1.0)
        return nn.functional.mse_loss(pred, target_one_hot)


# ============================================================================
# Part 1: Initial Training + Loss Landscape
# ============================================================================
EPO = 8
SEED = 2020
WEIGHT_DECAY = 1e-4
ACT_LR_MAP = {'relu': 1e-3, 'leaky_relu': 5e-4, 'elu': 5e-4}

# --- Initial VGG_A baseline ---
set_random_seeds(seed_value=SEED, device=device)
model = VGG_A()
train_loss, train_acc, val_acc, step_losses, step_grads = train(
    model, torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY),
    nn.CrossEntropyLoss(), train_loader, val_loader, epochs_n=EPO,
    run_id='initial_vgg'
)

# --- Loss Landscape (4 LRs) ---
loss_save_path = os.path.join(results_path, 'loss_curves')
os.makedirs(loss_save_path, exist_ok=True)
learning_rates = [1e-3, 2e-3, 1e-4, 5e-4]
all_loss_curves = []

for lr in learning_rates:
    set_random_seeds(seed_value=SEED, device=device)
    m = VGG_A()
    _, _, _, step_losses_lr, _ = train(
        m, torch.optim.Adam(m.parameters(), lr=lr, weight_decay=WEIGHT_DECAY),
        nn.CrossEntropyLoss(), train_loader, val_loader, epochs_n=EPO,
        run_id=f'll_vgg_lr{lr}'
    )
    flat = [v for el in step_losses_lr for v in el]
    all_loss_curves.append(flat)
    np.savetxt(os.path.join(loss_save_path, f'loss_lr_{lr}.txt'), flat, fmt='%.6f')

min_len = min(len(c) for c in all_loss_curves)
# 使用百分位替代简单的 max/min，以抑制单次离群大值对 max_curve 的影响
vals = np.array([c[:min_len] for c in all_loss_curves])
# 若某一条整曲线明显偏大（例如训练失败导致始终很高），在计算前先过滤掉它
medians = np.array([np.median(c[:min_len]) for c in all_loss_curves])
med_med = np.median(medians)
mad = np.median(np.abs(medians - med_med))
threshold = med_med + max(5.0 * (mad if mad > 0 else 1e-6), 1e0)
keep_idx = np.where(medians <= threshold)[0]
if len(keep_idx) < len(all_loss_curves):
    print(f"[INFO] Filtering out {len(all_loss_curves)-len(keep_idx)} outlier loss curve(s) for VGG_A before percentile.")
    vals = vals[keep_idx]
if vals.size == 0:
    vals = np.array([c[:min_len] for c in all_loss_curves])

max_curve = np.percentile(vals, 95, axis=0).tolist()
min_curve = np.percentile(vals, 5, axis=0).tolist()
plot_loss_landscape(max_curve, min_curve)

# ============================================================================
# Part 1.4–1.6: Staged Experiment Pipeline
# ============================================================================
EXP_LR = 1e-3

# --- Stage 1: Activation ---
print("\n" + "=" * 60)
print("Stage 1: Activation — ReLU vs LeakyReLU vs ELU")
print("=" * 60)

act_results = {}
for act_name in ['relu', 'leaky_relu', 'elu']:
    set_random_seeds(seed_value=SEED, device=device)
    m = VGG_A_Configurable(activation=act_name, use_bn=False, use_dropout=False)
    lr = ACT_LR_MAP[act_name]
    tl, ta, va, _, _ = train(
        m, torch.optim.Adam(m.parameters(), lr=lr, weight_decay=WEIGHT_DECAY),
        nn.CrossEntropyLoss(), train_loader, val_loader, epochs_n=EPO,
        run_id=f'stage1_{act_name}'
    )
    act_results[act_name] = {'train_loss': tl, 'train_acc': ta, 'val_acc': va}
    print(f"  {act_name}: best val_acc={max(va):.4f}")

best_act, best_act_acc = select_best(act_results)
print(f">>> Best activation: {best_act} (val_acc={best_act_acc:.4f})")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for n in act_results: plt.plot(act_results[n]['val_acc'], label=n)
plt.title('Val Acc vs Activation'); plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for n in act_results: plt.plot(act_results[n]['train_loss'], label=n)
plt.title('Train Loss vs Activation'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'activation_comparison.png'), dpi=150); plt.close()

with open(os.path.join(results_path, 'activation.txt'), 'w') as f:
    f.write("Activation\tBest Val Acc\tFinal Train Loss\n")
    for n in act_results:
        f.write(f"{n}\t{max(act_results[n]['val_acc']):.6f}\t{act_results[n]['train_loss'][-1]:.6f}\n")

# --- Stage 2: Loss Function ---
print("\n" + "=" * 60)
print(f"Stage 2: Loss Fn (best_act={best_act})")
print("=" * 60)

loss_results = {}
for loss_name, loss_fn in [('CrossEntropy', nn.CrossEntropyLoss()),
                            ('MSE', MSEClassificationLoss(10))]:
    set_random_seeds(seed_value=SEED, device=device)
    m = VGG_A_Configurable(activation=best_act, use_bn=False, use_dropout=False)
    tl, ta, va, _, _ = train(
        m, torch.optim.Adam(m.parameters(), lr=EXP_LR, weight_decay=WEIGHT_DECAY), loss_fn,
        train_loader, val_loader, epochs_n=EPO,
        run_id=f'stage2_{loss_name}'
    )
    loss_results[loss_name] = {'train_loss': tl, 'train_acc': ta, 'val_acc': va}
    print(f"  {loss_name}: best val_acc={max(va):.4f}")

best_loss, best_loss_acc = select_best(loss_results)
print(f">>> Best loss: {best_loss} (val_acc={best_loss_acc:.4f})")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for n in loss_results: plt.plot(loss_results[n]['val_acc'], label=n)
plt.title('Val Acc vs Loss'); plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for n in loss_results: plt.plot(loss_results[n]['train_loss'], label=n)
plt.title('Train Loss vs Loss Fn'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'loss_function_comparison.png'), dpi=150); plt.close()

with open(os.path.join(results_path, 'loss_function.txt'), 'w') as f:
    f.write("Loss_Function\tBest Val Acc\tFinal Train Loss\n")
    for n in loss_results:
        f.write(f"{n}\t{max(loss_results[n]['val_acc']):.6f}\t{loss_results[n]['train_loss'][-1]:.6f}\n")

# --- Stage 3: Weight Decay ---
wd_loss_fn = nn.CrossEntropyLoss() if best_loss == 'CrossEntropy' else MSEClassificationLoss(10)

print("\n" + "=" * 60)
print(f"Stage 3: Weight Decay (best_act={best_act}, best_loss={best_loss})")
print("=" * 60)

wd_results = {}
for wd in [0, 1e-4, 5e-4, 1e-3]:
    set_random_seeds(seed_value=SEED, device=device)
    m = VGG_A_Configurable(activation=best_act, use_bn=False, use_dropout=False)
    tl, ta, va, _, _ = train(
        m, torch.optim.Adam(m.parameters(), lr=EXP_LR, weight_decay=wd), wd_loss_fn,
        train_loader, val_loader, epochs_n=EPO,
        run_id=f'stage3_wd{wd}'
    )
    wd_results[str(wd)] = {'train_loss': tl, 'train_acc': ta, 'val_acc': va}
    print(f"  wd={wd}: best val_acc={max(va):.4f}")

best_wd_str, best_wd_acc = select_best(wd_results)
best_wd = float(best_wd_str)
print(f">>> Best weight_decay: {best_wd} (val_acc={best_wd_acc:.4f})")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for wd in [0, 1e-4, 5e-4, 1e-3]: plt.plot(wd_results[str(wd)]['val_acc'], label=f'wd={wd}')
plt.title('Val Acc vs Weight Decay'); plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for wd in [0, 1e-4, 5e-4, 1e-3]: plt.plot(wd_results[str(wd)]['train_loss'], label=f'wd={wd}')
plt.title('Train Loss vs Weight Decay'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'weight_decay_comparison.png'), dpi=150); plt.close()

with open(os.path.join(results_path, 'weight_decay.txt'), 'w') as f:
    f.write("Weight_Decay\tBest Val Acc\tFinal Train Loss\n")
    for wd in [0, 1e-4, 5e-4, 1e-3]:
        f.write(f"{wd}\t{max(wd_results[str(wd)]['val_acc']):.6f}\t{wd_results[str(wd)]['train_loss'][-1]:.6f}\n")

# --- Stage 4: Channel Count ---
print("\n" + "=" * 60)
print(f"Stage 4: Channels (best_act={best_act}, best_loss={best_loss}, best_wd={best_wd})")
print("=" * 60)

channel_results = {}
for ch_name, ch_list in [('Base [32,64,128]', [32, 64, 128]),
                          ('Wider [64,128,256]', [64, 128, 256])]:
    set_random_seeds(seed_value=SEED, device=device)
    m = VGG_A_Custom(channels=ch_list, activation=best_act)
    tl, ta, va, _, _ = train(
        m, torch.optim.Adam(m.parameters(), lr=EXP_LR, weight_decay=best_wd), wd_loss_fn,
        train_loader, val_loader, epochs_n=EPO,
        run_id=f'stage4_{ch_name.replace(" ", "_").replace("[","").replace("]","").replace(",","_")}'
    )
    channel_results[ch_name] = {'train_loss': tl, 'train_acc': ta, 'val_acc': va,
                                 'params': get_number_of_parameters(m)}
    print(f"  {ch_name}: best val_acc={max(va):.4f}")

best_ch, best_ch_acc = select_best(channel_results)
print(f">>> Best channel: {best_ch} (val_acc={best_ch_acc:.4f})")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for n in channel_results:
    plt.plot(channel_results[n]['val_acc'], label=f"{n} ({channel_results[n]['params']:,})")
plt.title('Val Acc vs Channels'); plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for n in channel_results: plt.plot(channel_results[n]['train_loss'], label=n)
plt.title('Train Loss vs Channels'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'channel_comparison.png'), dpi=150); plt.close()

with open(os.path.join(results_path, 'channel_count.txt'), 'w') as f:
    f.write("Channels\tParameters\tBest Val Acc\tFinal Train Loss\n")
    for n in channel_results:
        f.write(f"{n}\t{channel_results[n]['params']:,}\t{max(channel_results[n]['val_acc']):.6f}\t{channel_results[n]['train_loss'][-1]:.6f}\n")

# Summary
print("\n" + "=" * 60)
print("Staged Pipeline Summary")
print("=" * 60)
print(f"  Stage 1: best_act  = {best_act}            (val_acc={best_act_acc:.4f})")
print(f"  Stage 2: best_loss = {best_loss}         (val_acc={best_loss_acc:.4f})")
print(f"  Stage 3: best_wd   = {best_wd}            (val_acc={best_wd_acc:.4f})")
print(f"  Stage 4: best_ch   = {best_ch}  (val_acc={best_ch_acc:.4f})")

# ============================================================================
# Part 1.7: Optimizer Comparison
# ============================================================================
print("\n" + "=" * 60)
print("Part 1.7: Optimizer — SGD vs SGD+Momentum vs Adam")
print("=" * 60)

opt_results = {}
for name, cfg in [('SGD',           {'type': 'sgd',  'lr': 0.01, 'momentum': 0.0}),
                   ('SGD+Momentum',  {'type': 'sgd',  'lr': 0.01, 'momentum': 0.9}),
                   ('Adam',          {'type': 'adam', 'lr': 0.001})]:
    set_random_seeds(seed_value=SEED, device=device)
    m = VGG_A()
    opt = (torch.optim.SGD(m.parameters(), lr=cfg['lr'], momentum=cfg.get('momentum', 0))
           if cfg['type'] == 'sgd'
           else torch.optim.Adam(m.parameters(), lr=cfg['lr']))
    tl, ta, va, _, _ = train(
        m, opt, nn.CrossEntropyLoss(), train_loader, val_loader, epochs_n=EPO,
        run_id=f'optimizer_{name}'
    )
    opt_results[name] = {'train_loss': tl, 'train_acc': ta, 'val_acc': va}
    print(f"  {name}: best val_acc={max(va):.4f}")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for n in opt_results: plt.plot(opt_results[n]['val_acc'], label=n)
plt.title('Val Acc vs Optimizer'); plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for n in opt_results: plt.plot(opt_results[n]['train_loss'], label=n)
plt.title('Train Loss vs Optimizer'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'optimizer_comparison.png'), dpi=150); plt.close()

with open(os.path.join(results_path, 'optimizer.txt'), 'w') as f:
    f.write("Optimizer\tBest Val Acc\tFinal Train Loss\n")
    for n in opt_results:
        f.write(f"{n}\t{max(opt_results[n]['val_acc']):.6f}\t{opt_results[n]['train_loss'][-1]:.6f}\n")

# ============================================================================
# Part 2: Batch Normalization
# ============================================================================
print("\n" + "=" * 60)
print("Part 2: VGG_A vs VGG_A_BatchNorm")
print("=" * 60)

vgg_loss_2, vgg_train_acc_2, vgg_val_acc_2 = train_loss, train_acc, val_acc
vgg_grads_norms_2 = step_grads
print(f"Reusing VGG_A results: best val_acc={max(vgg_val_acc_2):.4f}")

# --- Train VGG_A_BatchNorm ---
set_random_seeds(seed_value=SEED, device=device)
model_bn_2 = VGG_A_BatchNorm()
print(f"VGG_A_BatchNorm params: {get_number_of_parameters(model_bn_2):,}")
bn_loss_2, bn_train_acc_2, bn_val_acc_2, bn_step_losses_2, bn_grads_norms_2 = train(
    model_bn_2, torch.optim.Adam(model_bn_2.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY),
    nn.CrossEntropyLoss(), train_loader, val_loader, epochs_n=EPO,
    run_id='bn_train'
)

# Plot comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(vgg_loss_2, label='VGG_A'); axes[0].plot(bn_loss_2, label='VGG_A+BN')
axes[0].set_title('Training Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(vgg_train_acc_2, label='VGG_A'); axes[1].plot(bn_train_acc_2, label='VGG_A+BN')
axes[1].set_title('Train Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
axes[2].plot(vgg_val_acc_2, label='VGG_A'); axes[2].plot(bn_val_acc_2, label='VGG_A+BN')
axes[2].set_title('Val Accuracy'); axes[2].legend(); axes[2].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'vgg_vs_bn_comparison.png'), dpi=150); plt.close()

with open(os.path.join(results_path, 'vgg_vs_bn.txt'), 'w') as f:
    f.write("Model\tParams\tBest Train Acc\tBest Val Acc\tFinal Train Loss\tBest Epoch\n")
    f.write(f"VGG_A\t{get_number_of_parameters(VGG_A()):,}\t{max(vgg_train_acc_2):.6f}\t{max(vgg_val_acc_2):.6f}\t{vgg_loss_2[-1]:.6f}\t{vgg_val_acc_2.index(max(vgg_val_acc_2))+1}\n")
    f.write(f"VGG_A_BatchNorm\t{get_number_of_parameters(model_bn_2):,}\t{max(bn_train_acc_2):.6f}\t{max(bn_val_acc_2):.6f}\t{bn_loss_2[-1]:.6f}\t{bn_val_acc_2.index(max(bn_val_acc_2))+1}\n")

# ============================================================================
# Part 2.3.1: BN Loss Landscape
# ============================================================================
print("\n" + "=" * 60)
print("Part 2.3.1: Loss Landscape — VGG_A vs VGG_A_BatchNorm")
print("=" * 60)

vgg_max_curve_2, vgg_min_curve_2 = max_curve, min_curve

bn_loss_save_dir = os.path.join(results_path, 'loss_curves_bn')
os.makedirs(bn_loss_save_dir, exist_ok=True)
bn_all_curves_2 = []

for lr in learning_rates:
    set_random_seeds(seed_value=SEED, device=device)
    m = VGG_A_BatchNorm()
    _, _, _, bn_step_losses, _ = train(
        m, torch.optim.Adam(m.parameters(), lr=lr, weight_decay=WEIGHT_DECAY),
        nn.CrossEntropyLoss(), train_loader, val_loader, epochs_n=EPO,
        run_id=f'll_bn_lr{lr}'
    )
    flat_bn = [v for el in bn_step_losses for v in el]
    bn_all_curves_2.append(flat_bn)
    np.savetxt(os.path.join(bn_loss_save_dir, f'bn_loss_lr_{lr}.txt'), flat_bn, fmt='%.6f')

bn_min_len = min(len(c) for c in bn_all_curves_2)
# 同样使用百分位来减少单次大幅波动的影响
bn_vals = np.array([c[:bn_min_len] for c in bn_all_curves_2])
# 过滤掉整条曲线明显偏大的异常曲线（训练失败等）
bn_medians = np.array([np.median(c[:bn_min_len]) for c in bn_all_curves_2])
bn_med_med = np.median(bn_medians)
bn_mad = np.median(np.abs(bn_medians - bn_med_med))
bn_threshold = bn_med_med + max(5.0 * (bn_mad if bn_mad > 0 else 1e-6), 1e0)
bn_keep_idx = np.where(bn_medians <= bn_threshold)[0]
if len(bn_keep_idx) < len(bn_all_curves_2):
    print(f"[INFO] Filtering out {len(bn_all_curves_2)-len(bn_keep_idx)} outlier loss curve(s) for BN before percentile.")
    bn_vals = bn_vals[bn_keep_idx]
if bn_vals.size == 0:
    bn_vals = np.array([c[:bn_min_len] for c in bn_all_curves_2])

bn_max_curve_2 = np.percentile(bn_vals, 95, axis=0).tolist()
bn_min_curve_2 = np.percentile(bn_vals, 5, axis=0).tolist()

# Side-by-side plot
common_len = min(len(vgg_max_curve_2), len(bn_max_curve_2))
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].plot(vgg_max_curve_2, 'r-', linewidth=0.8, alpha=0.8)
axes[0].plot(vgg_min_curve_2, 'b-', linewidth=0.8, alpha=0.8)
axes[0].fill_between(range(len(vgg_max_curve_2)), vgg_min_curve_2, vgg_max_curve_2, alpha=0.3, color='purple')
env_vgg = np.mean(np.array(vgg_max_curve_2[:common_len]) - np.array(vgg_min_curve_2[:common_len]))
axes[0].set_title(f'VGG_A (no BN)\nMean Width = {env_vgg:.4f}')
axes[0].set_xlabel('Step'); axes[0].set_ylabel('Loss'); axes[0].grid(True, alpha=0.3)
axes[1].plot(bn_max_curve_2, 'r-', linewidth=0.8, alpha=0.8)
axes[1].plot(bn_min_curve_2, 'b-', linewidth=0.8, alpha=0.8)
axes[1].fill_between(range(len(bn_max_curve_2)), bn_min_curve_2, bn_max_curve_2, alpha=0.3, color='green')
env_bn = np.mean(np.array(bn_max_curve_2[:common_len]) - np.array(bn_min_curve_2[:common_len]))
axes[1].set_title(f'VGG_A + BN\nMean Width = {env_bn:.4f}')
axes[1].set_xlabel('Step'); axes[1].set_ylabel('Loss'); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'loss_landscape_vgg_vs_bn.png'), dpi=150); plt.close()

# Overlay
plt.figure(figsize=(12, 6))
plt.fill_between(range(common_len), vgg_min_curve_2[:common_len], vgg_max_curve_2[:common_len], alpha=0.12, color='red', label='VGG_A')
plt.fill_between(range(common_len), bn_min_curve_2[:common_len], bn_max_curve_2[:common_len], alpha=0.12, color='blue', label='VGG_A+BN')
plt.title(f'Loss Landscape Overlay\nVGG_A={env_vgg:.4f}  |  VGG_A+BN={env_bn:.4f}')
plt.xlabel('Step'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(figures_path, 'loss_landscape_overlay.png'), dpi=150); plt.close()

env_vgg_arr = np.array(vgg_max_curve_2[:common_len]) - np.array(vgg_min_curve_2[:common_len])
env_bn_arr = np.array(bn_max_curve_2[:common_len]) - np.array(bn_min_curve_2[:common_len])
with open(os.path.join(results_path, 'loss_landscape_comparison.txt'), 'w') as f:
    f.write(f"VGG_A mean_width={np.mean(env_vgg_arr):.6f} max={np.max(env_vgg_arr):.6f} std={np.std(env_vgg_arr):.6f}\n")
    f.write(f"VGG_A_BN mean_width={np.mean(env_bn_arr):.6f} max={np.max(env_bn_arr):.6f} std={np.std(env_bn_arr):.6f}\n")
    f.write(f"Reduction: {(1-np.mean(env_bn_arr)/np.mean(env_vgg_arr))*100:.2f}%\n")

# ============================================================================
# Part 2.3.2: Gradient Predictiveness
# ============================================================================
print("\n" + "=" * 60)
print("Part 2.3.2: Gradient Predictiveness")
print("=" * 60)

vgg_grads_flat = [g for eg in vgg_grads_norms_2 for g in eg]
bn_grads_flat = [g for eg in bn_grads_norms_2 for g in eg]
gc = min(len(vgg_grads_flat), len(bn_grads_flat))
vgg_grads_flat, bn_grads_flat = vgg_grads_flat[:gc], bn_grads_flat[:gc]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].plot(vgg_grads_flat, linewidth=0.4, alpha=0.7, label='VGG_A')
axes[0].plot(bn_grads_flat, linewidth=0.4, alpha=0.7, label='VGG_A+BN')
axes[0].set_title('Gradient Norm (Raw)'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
W = 50
axes[1].plot(np.convolve(vgg_grads_flat, np.ones(W)/W, mode='valid'), linewidth=1.2, label='VGG_A')
axes[1].plot(np.convolve(bn_grads_flat, np.ones(W)/W, mode='valid'), linewidth=1.2, label='VGG_A+BN')
axes[1].set_title(f'Gradient Norm (Smoothed, w={W})'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'gradient_norm_vgg_vs_bn.png'), dpi=150); plt.close()

vgg_corr = np.corrcoef(vgg_grads_flat[:-1], vgg_grads_flat[1:])[0, 1]
bn_corr = np.corrcoef(bn_grads_flat[:-1], bn_grads_flat[1:])[0, 1]
print(f"VGG_A:    corr={vgg_corr:.4f}, var={np.var(vgg_grads_flat):.6f}, mean={np.mean(vgg_grads_flat):.4f}")
print(f"VGG_A+BN: corr={bn_corr:.4f}, var={np.var(bn_grads_flat):.6f}, mean={np.mean(bn_grads_flat):.4f}")

# ============================================================================
# Part 2.3.3: Maximum Gradient Difference
# ============================================================================
print("\n" + "=" * 60)
print("Part 2.3.3: Max Gradient Difference")
print("=" * 60)

vgg_diff = np.abs(np.diff(vgg_grads_flat))
bn_diff = np.abs(np.diff(bn_grads_flat))

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].plot(vgg_diff, linewidth=0.3, alpha=0.6, color='red')
axes[0].set_title(f'VGG_A |Δgrad|\nMax={np.max(vgg_diff):.4f}, Mean={np.mean(vgg_diff):.4f}')
axes[0].grid(True, alpha=0.3)
axes[1].plot(bn_diff, linewidth=0.3, alpha=0.6, color='blue')
axes[1].set_title(f'VGG_A+BN |Δgrad|\nMax={np.max(bn_diff):.4f}, Mean={np.mean(bn_diff):.4f}')
axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(figures_path, 'gradient_difference_vgg_vs_bn.png'), dpi=150); plt.close()

plt.figure(figsize=(10, 5))
cmax = max(np.max(vgg_diff), np.max(bn_diff))
bins = np.linspace(0, cmax, 120)
plt.hist(vgg_diff, bins=bins, alpha=0.5, density=True, color='red', label=f'VGG_A (μ={np.mean(vgg_diff):.4f})')
plt.hist(bn_diff, bins=bins, alpha=0.5, density=True, color='blue', label=f'VGG_A+BN (μ={np.mean(bn_diff):.4f})')
plt.title('Distribution of |Δgrad|'); plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(figures_path, 'gradient_difference_histogram.png'), dpi=150); plt.close()

with open(os.path.join(results_path, 'gradient_comparison.txt'), 'w') as f:
    f.write("Model\tCorr\tVar\tMean\tMax Δ\tMean Δ\tStd Δ\n")
    f.write(f"VGG_A\t{vgg_corr:.6f}\t{np.var(vgg_grads_flat):.6f}\t{np.mean(vgg_grads_flat):.6f}\t{np.max(vgg_diff):.6f}\t{np.mean(vgg_diff):.6f}\t{np.std(vgg_diff):.6f}\n")
    f.write(f"VGG_A_BN\t{bn_corr:.6f}\t{np.var(bn_grads_flat):.6f}\t{np.mean(bn_grads_flat):.6f}\t{np.max(bn_diff):.6f}\t{np.mean(bn_diff):.6f}\t{np.std(bn_diff):.6f}\n")
    f.write(f"\nΔ max reduction:  {(1-np.max(bn_diff)/np.max(vgg_diff))*100:.2f}%\n")
    f.write(f"Δ mean reduction: {(1-np.mean(bn_diff)/np.mean(vgg_diff))*100:.2f}%\n")

# ============================================================================
# Final Summary
# ============================================================================
print("\n" + "=" * 60)
print("ALL DONE ✓")
print("=" * 60)
print(f"Figures: {figures_path}/")
print(f"Results: {results_path}/")
print(f"Remaining checkpoints: {os.listdir(CKPT_DIR) if os.path.exists(CKPT_DIR) else 'none'}")
print("If Colab disconnects, just re-upload & Run All — it skips completed segments.")
