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

from models.vgg import VGG_A
from models.vgg import VGG_A_BatchNorm
from models.vgg import VGG_A_Configurable
from models.vgg import get_number_of_parameters
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = [0,1,2,3]
num_workers = 0  # Windows 必须为 0（无 __main__ guard），Colab/Linux 可改为 2
batch_size = 128

# add our package dir to path 
module_path = os.path.dirname(os.getcwd())
home_path = module_path
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')
results_path = os.path.join(home_path, 'reports', 'results')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

# Make sure you are using the right device.
device_id = device_id
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))



# Initialize your data loader and
# make sure that dataloader works
# as expected by observing one
# sample from it.
train_loader = get_cifar_loader(train=True, num_workers=num_workers)
val_loader = get_cifar_loader(train=False, num_workers=num_workers)
for X,y in train_loader:
    # Add code as needed: 验证数据形状、数值范围，并保存一张样本图
    print(f"Batch X shape: {X.shape}, y shape: {y.shape}")
    print(f"X value range: [{X.min():.3f}, {X.max():.3f}]")
    # 保存一张反归一化后的样本图片
    os.makedirs(figures_path, exist_ok=True)
    img = np.transpose(X[0].cpu().numpy(), [1, 2, 0])
    plt.imshow(img * 0.5 + 0.5)  # 反归一化：将 [-1,1] 映射回 [0,1]
    plt.savefig(os.path.join(figures_path, 'sample_cifar10.png'))
    plt.close()
    print("Sample image saved to reports/figures/sample_cifar10.png")
    break



# This function is used to calculate the accuracy of model classification
def get_accuracy(model, loader):
    ## --------------------
    # Add code as needed: 计算模型在给定 loader 上的分类准确率
    #
    # 算法原理：
    #   对每个 batch 做前向传播 → argmax 取预测类别 → 与真实标签比较
    #   必须使用 model.eval() 关闭 Dropout/BN 训练模式
    #   必须使用 torch.no_grad() 禁用梯度计算以节省显存
    #
    # 复杂度：O(N * F)，N=样本数，F=单样本前向传播计算量
    ## --------------------
    model = model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            predictions = model(x)
            _, predicted = predictions.max(1)  # 取 logits 最大值的索引
            correct += (predicted == y).sum().item()
            total += y.size(0)
    return correct / total

# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            # You may need to record some variable values here
            # if you want to get loss gradient, use
            # grad = model.classifier[4].weight.grad.clone()
            ## --------------------
            # Add your code: 记录当前 step 的 loss 值，累积到 epoch loss
            # loss.item() 将标量 tensor 转为 Python float，不保留计算图
            loss_list.append(loss.item())
            learning_curve[epoch] += loss.item()
            ## --------------------
            loss.backward()
            # 记录分类器最后一层权重的梯度范数（用于分析梯度变化）
            # clone() 复制一份，避免后续 optimizer.step() 修改原始梯度
            grad.append(model.classifier[-1].weight.grad.clone().norm().item())
            optimizer.step()

        losses_list.append(loss_list)
        grads.append(grad)
        # clear_output 仅在 IPython/Jupyter 环境下有效，终端运行时会自动跳过
        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                display.clear_output(wait=True)
        except Exception:
            pass
        f, axes = plt.subplots(1, 2, figsize=(15, 3))

        learning_curve[epoch] /= batches_n
        axes[0].plot(learning_curve)

        # Test your model and save figure here (not required)
        # remember to use model.eval()
        ## --------------------
        # Add code as needed: 计算验证集准确率，更新曲线，保存最佳模型
        train_acc = get_accuracy(model, train_loader)
        val_acc = get_accuracy(model, val_loader)
        train_accuracy_curve[epoch] = train_acc
        val_accuracy_curve[epoch] = val_acc

        # 追踪并保存验证集上最佳模型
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

        # 实时绘制训练曲线
        axes[0].clear()
        axes[0].plot(learning_curve[:epoch+1])
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].grid(True, alpha=0.3)
        axes[1].clear()
        axes[1].plot(train_accuracy_curve[:epoch+1], label='Train Acc')
        axes[1].plot(val_accuracy_curve[:epoch+1], label='Val Acc')
        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        plt.savefig(os.path.join(figures_path, 'train_curves.png'))
        plt.close(f)  # 释放 figure 对象，避免内存泄漏
        ## --------------------

    return learning_curve, train_accuracy_curve, val_accuracy_curve, losses_list, grads


# Train your model
# feel free to modify
epo = 20
loss_save_path = ''
grad_save_path = ''

set_random_seeds(seed_value=2020, device=device)
model = VGG_A()
lr = 0.001
optimizer = torch.optim.Adam(model.parameters(), lr = lr)
criterion = nn.CrossEntropyLoss()
train_loss, train_acc, val_acc, step_losses, step_grads = train(model, optimizer, criterion, train_loader, val_loader, epochs_n=epo)
np.savetxt(os.path.join(loss_save_path, 'loss.txt'), train_loss, fmt='%s', delimiter=' ')
np.savetxt(os.path.join(grad_save_path, 'grads.txt'), step_grads, fmt='%s', delimiter=' ')

# Maintain two lists: max_curve and min_curve,
# select the maximum value of loss in all models
# on the same step, add it to max_curve, and
# the minimum value to min_curve
min_curve = []
max_curve = []
## --------------------
# Add your code: 用多个学习率训练，收集每条 loss 曲线，
# 然后在每个 step 上计算 max_curve 和 min_curve（即 loss landscape 的包络）
#
# 算法原理：
#   Loss Landscape 实验中，不同学习率相当于在参数空间中沿不同方向探索。
#   在每个 step t：
#     max_curve[t] = max{ loss_lr0[t], loss_lr1[t], ... }  ← 最差情况的 loss
#     min_curve[t] = min{ loss_lr0[t], loss_lr1[t], ... }  ← 最好情况的 loss
#   包络宽度 (max-min) 反映 loss landscape 的平坦度：
#     窄 → 对学习率不敏感 → 优化地形平坦
#     宽 → 对学习率敏感 → 优化地形崎岖
## --------------------
loss_save_path = os.path.join(results_path, 'loss_curves')
os.makedirs(loss_save_path, exist_ok=True)
learning_rates = [1e-3, 2e-3, 1e-4, 5e-4]
all_loss_curves = []  # 每个元素是一条完整的 step-level loss 列表

for lr in learning_rates:
    set_random_seeds(seed_value=2020, device=device)
    model = VGG_A()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    _, _, _, step_losses, _ = train(
        model, optimizer, criterion, train_loader, val_loader, epochs_n=epo
    )
    # step_losses 是 list[list[float]]：每个 epoch 一个 list of step losses
    # 将其展平为一维序列
    flat_losses = [loss_val for epoch_losses in step_losses for loss_val in epoch_losses]
    all_loss_curves.append(flat_losses)
    np.savetxt(os.path.join(loss_save_path, f'loss_lr_{lr}.txt'), flat_losses, fmt='%.6f')
    print(f"LR={lr}: collected {len(flat_losses)} steps of loss values")

# 对齐所有曲线到最短长度，然后取每个 step 的 max/min
min_len = min(len(curve) for curve in all_loss_curves)
for t in range(min_len):
    step_values = [curve[t] for curve in all_loss_curves]
    max_curve.append(max(step_values))
    min_curve.append(min(step_values))
print(f"min_curve / max_curve computed: length={len(min_curve)}")

# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape(max_curve, min_curve, save_path=None):
    ## --------------------
    # Add your code: 绘制 loss landscape —— 填充 min/max 曲线间的区域
    #
    # 解读方法：
    #   - 包络区域窄 → loss landscape 平坦 → 对超参数鲁棒
    #   - 包络区域宽 → loss landscape 崎岖 → 对学习率敏感
    #   - fill_between 的阴影区域直观展示了 loss 在不同学习率下的波动范围
    #
    # plt.fill_between(x, y1, y2, alpha) 的 alpha 控制透明度
    ## --------------------
    steps = range(len(max_curve))
    plt.figure(figsize=(10, 6))
    plt.plot(steps, max_curve, 'r-', linewidth=0.8, alpha=0.8, label='Max Loss')
    plt.plot(steps, min_curve, 'b-', linewidth=0.8, alpha=0.8, label='Min Loss')
    plt.fill_between(steps, min_curve, max_curve, alpha=0.3, color='purple',
                     label='Loss Envelope')
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.title('Loss Landscape (VGG_A)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path is None:
        save_path = os.path.join(figures_path, 'loss_landscape.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Loss landscape saved to {save_path}")

# 调用绘图函数
plot_loss_landscape(max_curve, min_curve)


# ============================================================================
# ## 1.4-1.6 Staged Experiment Pipeline
# ============================================================================
# 按顺序执行：激活函数 → 损失函数 → 权重衰减 → 通道数，共 3+2+4+2 = 11 组实验。
# 每阶段选出 best val_acc 的配置，作为下一阶段的固定条件。
#
# Stage 1 (1.6): Activation  — ReLU / LeakyReLU / ELU       (固定: VGG_A, Adam, CE, wd=0)
# Stage 2 (1.5): Loss Fn     — CrossEntropy / MSE            (固定: best act)
# Stage 3 (1.5): Weight Decay — 0 / 1e-4 / 5e-4 / 1e-3      (固定: best act + best loss)
# Stage 4 (1.4): Channels    — [32,64,128] / [64,128,256]   (固定: best act + best loss + best wd)
# ============================================================================

EPO_EXP = 20  # 统一 epochs 数
LR_EXP = 1e-3
SEED_EXP = 2020


def select_best(results_dict):
    """返回 val_acc 最高的配置名和对应的 best val_acc 值。"""
    best_name = max(results_dict, key=lambda k: max(results_dict[k]['val_acc']))
    best_acc = max(results_dict[best_name]['val_acc'])
    return best_name, best_acc


# ======================================================================
# Stage 1 (1.6): Activation Function Comparison
# ======================================================================
print("\n" + "=" * 60)
print("Stage 1 (1.6): Activation Function Comparison — ReLU vs LeakyReLU vs ELU")
print("=" * 60)

activation_list = ['relu', 'leaky_relu', 'elu']
act_results = {}

for act_name in activation_list:
    set_random_seeds(seed_value=SEED_EXP, device=device)
    model = VGG_A_Configurable(activation=act_name, use_bn=False, use_dropout=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_EXP)
    criterion = nn.CrossEntropyLoss()
    train_loss, train_acc, val_acc, _, _ = train(
        model, optimizer, criterion, train_loader, val_loader, epochs_n=EPO_EXP
    )
    act_results[act_name] = {
        'train_loss': train_loss,
        'train_acc': train_acc,
        'val_acc': val_acc,
    }
    print(f"  Activation={act_name}: best val_acc={max(val_acc):.4f}, "
          f"final train_loss={train_loss[-1]:.4f}")

best_act, best_act_acc = select_best(act_results)
print(f">>> Best activation: {best_act} (val_acc={best_act_acc:.4f})")

# Plot activation comparison
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for name in activation_list:
    plt.plot(act_results[name]['val_acc'], label=name)
plt.title('Validation Accuracy vs Activation')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for name in activation_list:
    plt.plot(act_results[name]['train_loss'], label=name)
plt.title('Training Loss vs Activation')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'activation_comparison.png'), dpi=150)
plt.close()
print("[INFO] Activation comparison saved to reports/figures/activation_comparison.png")

# Save activation results
with open(os.path.join(results_path, 'activation.txt'), 'w') as f:
    f.write("Activation\tBest Val Acc\tFinal Train Loss\n")
    for name in activation_list:
        f.write(f"{name}\t{max(act_results[name]['val_acc']):.6f}\t"
                f"{act_results[name]['train_loss'][-1]:.6f}\n")


# ======================================================================
# Stage 2 (1.5): Loss Function Comparison — CrossEntropy vs MSE
# ======================================================================
print("\n" + "=" * 60)
print(f"Stage 2 (1.5): Loss Function Comparison — CrossEntropy vs MSE")
print(f"  (using best activation: {best_act})")
print("=" * 60)


class MSEClassificationLoss(nn.Module):
    """MSE loss for classification: one-hot encode targets, then compute MSE.

    MSE = (1/N) * ||pred - one_hot(target)||_2^2
    与 CrossEntropy 的区别：MSE 对预测错误的惩罚是二次的（更宽容），
    且梯度与误差成正比而非 softmax 概率差。
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, pred, target):
        target_one_hot = torch.zeros_like(pred).scatter_(
            1, target.unsqueeze(1), 1.0
        )
        return nn.functional.mse_loss(pred, target_one_hot)


loss_configs = {
    'CrossEntropy': nn.CrossEntropyLoss(),
    'MSE': MSEClassificationLoss(num_classes=10),
}
loss_results = {}

for loss_name, loss_fn in loss_configs.items():
    set_random_seeds(seed_value=SEED_EXP, device=device)
    model = VGG_A_Configurable(activation=best_act, use_bn=False, use_dropout=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_EXP)
    train_loss, train_acc, val_acc, _, _ = train(
        model, optimizer, loss_fn, train_loader, val_loader, epochs_n=EPO_EXP
    )
    loss_results[loss_name] = {
        'train_loss': train_loss,
        'train_acc': train_acc,
        'val_acc': val_acc,
    }
    print(f"  Loss={loss_name}: best val_acc={max(val_acc):.4f}, "
          f"final train_loss={train_loss[-1]:.4f}")

best_loss, best_loss_acc = select_best(loss_results)
print(f">>> Best loss: {best_loss} (val_acc={best_loss_acc:.4f})")

# Plot loss function comparison
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for name in loss_configs:
    plt.plot(loss_results[name]['val_acc'], label=name)
plt.title('Validation Accuracy vs Loss Function')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for name in loss_configs:
    plt.plot(loss_results[name]['train_loss'], label=name)
plt.title('Training Loss vs Loss Function')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'loss_function_comparison.png'), dpi=150)
plt.close()
print("[INFO] Loss function comparison saved to reports/figures/loss_function_comparison.png")

# Save loss results
with open(os.path.join(results_path, 'loss_function.txt'), 'w') as f:
    f.write("Loss_Function\tBest Val Acc\tFinal Train Loss\n")
    for name in loss_configs:
        f.write(f"{name}\t{max(loss_results[name]['val_acc']):.6f}\t"
                f"{loss_results[name]['train_loss'][-1]:.6f}\n")


# ======================================================================
# Stage 3 (1.5): Weight Decay Tuning  — 0 / 1e-4 / 5e-4 / 1e-3
# ======================================================================
print("\n" + "=" * 60)
print(f"Stage 3 (1.5): Weight Decay Tuning — 0 / 1e-4 / 5e-4 / 1e-3")
print(f"  (using best activation: {best_act}, best loss: {best_loss})")
print("=" * 60)

weight_decay_values = [0, 1e-4, 5e-4, 1e-3]
wd_results = {}

# 确定 loss function
if best_loss == 'CrossEntropy':
    wd_loss_fn = nn.CrossEntropyLoss()
else:
    wd_loss_fn = MSEClassificationLoss(num_classes=10)

for wd in weight_decay_values:
    set_random_seeds(seed_value=SEED_EXP, device=device)
    model = VGG_A_Configurable(activation=best_act, use_bn=False, use_dropout=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_EXP, weight_decay=wd)
    train_loss, train_acc, val_acc, _, _ = train(
        model, optimizer, wd_loss_fn, train_loader, val_loader, epochs_n=EPO_EXP
    )
    wd_results[wd] = {
        'train_loss': train_loss,
        'train_acc': train_acc,
        'val_acc': val_acc,
    }
    print(f"  weight_decay={wd}: best val_acc={max(val_acc):.4f}, "
          f"final train_loss={train_loss[-1]:.4f}")

best_wd, best_wd_acc = select_best(wd_results)
print(f">>> Best weight_decay: {best_wd} (val_acc={best_wd_acc:.4f})")

# Plot weight decay comparison
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for wd in weight_decay_values:
    plt.plot(wd_results[wd]['val_acc'], label=f'wd={wd}')
plt.title('Validation Accuracy vs Weight Decay')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for wd in weight_decay_values:
    plt.plot(wd_results[wd]['train_loss'], label=f'wd={wd}')
plt.title('Training Loss vs Weight Decay')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'weight_decay_comparison.png'), dpi=150)
plt.close()
print("[INFO] Weight decay comparison saved to reports/figures/weight_decay_comparison.png")

# Save weight decay results
with open(os.path.join(results_path, 'weight_decay.txt'), 'w') as f:
    f.write("Weight_Decay\tBest Val Acc\tFinal Train Loss\n")
    for wd in weight_decay_values:
        f.write(f"{wd}\t{max(wd_results[wd]['val_acc']):.6f}\t"
                f"{wd_results[wd]['train_loss'][-1]:.6f}\n")


# ======================================================================
# Stage 4 (1.4): Channel Count Comparison — [32,64,128] vs [64,128,256]
# ======================================================================
print("\n" + "=" * 60)
print(f"Stage 4 (1.4): Channel Count Comparison")
print(f"  (using best act: {best_act}, best loss: {best_loss}, best wd: {best_wd})")
print("=" * 60)

channel_configs = {
    'Base [32,64,128]':   [32, 64, 128],
    'Wider [64,128,256]': [64, 128, 256],
}
channel_results = {}

for ch_name, ch_list in channel_configs.items():
    set_random_seeds(seed_value=SEED_EXP, device=device)
    model = VGG_A_Custom(channels=ch_list, activation=best_act)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_EXP, weight_decay=best_wd)
    train_loss, train_acc, val_acc, _, _ = train(
        model, optimizer, wd_loss_fn, train_loader, val_loader, epochs_n=EPO_EXP
    )
    channel_results[ch_name] = {
        'train_loss': train_loss,
        'train_acc': train_acc,
        'val_acc': val_acc,
        'params': get_number_of_parameters(model),
    }
    print(f"  {ch_name} (params={get_number_of_parameters(model):,}): "
          f"best val_acc={max(val_acc):.4f}, final train_loss={train_loss[-1]:.4f}")

best_ch, best_ch_acc = select_best(channel_results)
print(f">>> Best channel config: {best_ch} (val_acc={best_ch_acc:.4f})")

# Plot channel comparison
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for name in channel_configs:
    plt.plot(channel_results[name]['val_acc'],
             label=f"{name} ({channel_results[name]['params']:,} params)")
plt.title('Validation Accuracy vs Channel Count')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for name in channel_configs:
    plt.plot(channel_results[name]['train_loss'], label=name)
plt.title('Training Loss vs Channel Count')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'channel_comparison.png'), dpi=150)
plt.close()
print("[INFO] Channel comparison saved to reports/figures/channel_comparison.png")

# Save channel results
with open(os.path.join(results_path, 'channel_count.txt'), 'w') as f:
    f.write("Channels\tParameters\tBest Val Acc\tFinal Train Loss\n")
    for name in channel_configs:
        f.write(f"{name}\t{channel_results[name]['params']:,}\t"
                f"{max(channel_results[name]['val_acc']):.6f}\t"
                f"{channel_results[name]['train_loss'][-1]:.6f}\n")


# ======================================================================
# Stage Pipeline Summary
# ======================================================================
print("\n" + "=" * 60)
print("1.4-1.6 Staged Pipeline Complete — Summary")
print("=" * 60)
print(f"  Stage 1 (Activation):  best = {best_act}            (val_acc={best_act_acc:.4f})")
print(f"  Stage 2 (Loss Fn):     best = {best_loss}         (val_acc={best_loss_acc:.4f})")
print(f"  Stage 3 (Weight Decay):best = {best_wd}            (val_acc={best_wd_acc:.4f})")
print(f"  Stage 4 (Channels):    best = {best_ch}  (val_acc={best_ch_acc:.4f})")
print(f"  Figures saved to: {figures_path}/")
print(f"  Results saved to:  {results_path}/")
print("=" * 60)


# ============================================================================
# ## 1.7 Optimizer Experiment (SGD vs SGD+Momentum vs Adam)
# ============================================================================
# 算法原理：
#   SGD:           w_{t+1} = w_t - lr * g_t
#   SGD+Momentum:  v_{t+1} = μ*v_t - lr*g_t,  w_{t+1} = w_t + v_{t+1}
#   Adam:          自适应学习率，结合一阶动量 m_t 和二阶动量 v_t
#   控制变量：模型 VGG_A、lr=1e-3 (SGD) / 1e-3 (Adam)、weight_decay=0
# ============================================================================

optimizer_configs = {
    'SGD':           {'type': 'sgd',     'lr': 0.01, 'momentum': 0.0},
    'SGD+Momentum':  {'type': 'sgd',     'lr': 0.01, 'momentum': 0.9},
    'Adam':          {'type': 'adam',    'lr': 0.001, 'momentum': None},
}
opt_results = {}
epo_opt = 20

for name, cfg in optimizer_configs.items():
    set_random_seeds(seed_value=2020, device=device)
    model = VGG_A()
    if cfg['type'] == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'])
    elif cfg['type'] == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    else:
        raise ValueError(f"Unknown optimizer type: {cfg['type']}")
    criterion = nn.CrossEntropyLoss()
    train_loss, train_acc, val_acc, _, _ = train(
        model, optimizer, criterion, train_loader, val_loader, epochs_n=epo_opt
    )
    opt_results[name] = {
        'train_loss': train_loss,
        'train_acc': train_acc,
        'val_acc': val_acc,
    }
    print(f"Optimizer {name}: best val_acc={max(val_acc):.4f}, final train_loss={train_loss[-1]:.4f}")

# 绘图：不同优化器的验证准确率对比
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for name in optimizer_configs:
    plt.plot(opt_results[name]['val_acc'], label=name)
plt.title('Validation Accuracy vs Optimizer')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
for name in optimizer_configs:
    plt.plot(opt_results[name]['train_loss'], label=name)
plt.title('Training Loss vs Optimizer')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'optimizer_comparison.png'), dpi=150)
plt.close()
print("[INFO] Optimizer comparison saved to reports/figures/optimizer_comparison.png")

# 保存文本结果
opt_save_path = os.path.join(results_path, 'optimizer.txt')
with open(opt_save_path, 'w') as f:
    f.write("Optimizer\tBest Val Acc\tFinal Train Loss\n")
    for name in optimizer_configs:
        f.write(f"{name}\t{max(opt_results[name]['val_acc']):.6f}\t{opt_results[name]['train_loss'][-1]:.6f}\n")
print(f"[INFO] Optimizer results saved to {opt_save_path}")


# ============================================================================
# ## Part 2: Batch Normalization — Optimization Analysis
# ============================================================================
# 本节目标：
#   2.2   VGG-A 加/不加 BN 的训练行为对比（loss/accuracy 曲线、参数量）
#   2.3.1 Loss Landscape 对比（BN 是否缩小包络宽度 → 使优化地形更平坦）
#   2.3.2 Gradient Predictiveness（BN 是否提高相邻步梯度的相关性）
#   2.3.3 Maximum Gradient Difference（BN 是否减少梯度的剧烈跳跃）
#
# 所有子实验采用控制变量法：相同 seed / lr / optimizer / epochs，
# 仅改变是否插入 BatchNorm 层。
# ============================================================================


# ---------------------------------------------------------------------------
# ## 2.2 VGG-A With and Without Batch Normalization
# ---------------------------------------------------------------------------
# 算法原理：
#   BatchNorm 对每个 mini-batch 的卷积输出按通道做标准化：
#     μ_B ← mean(x),  σ²_B ← var(x)
#     x̂ = (x - μ_B) / √(σ²_B + ε)
#     y = γ·x̂ + β          （γ,β 是可学习的缩放/平移参数）
#   这带来四个关键效果：
#     (a) 减少 Internal Covariate Shift → 每层输入分布稳定
#     (b) 平滑 Loss Landscape → 梯度更可预测，训练更稳定
#     (c) 允许更大学习率 → 权重缩放被 BN 抵消
#     (d) 轻微正则化效果 → mini-batch 统计量的随机性引入噪声
#
# 实验设计：
#   同时训练 VGG_A 和 VGG_A_BatchNorm（相同 seed=2020、lr=1e-3、Adam、
#   CrossEntropyLoss、epochs=20），记录 per-epoch loss/accuracy 和
#   per-step gradient norm，用于后续所有 Part 2 分析。
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("Part 2.2: VGG_A vs VGG_A_BatchNorm Training Comparison")
print("=" * 60)

EPO_BN = 20
BN_LR = 1e-3
SEED_BN = 2020

# --- Train VGG_A (baseline, no BN) ---
# 因为 Part 1 中的 VGG_A 训练结果存在 train_loss/train_acc/val_acc/step_grads
# 变量中（line 205），这里直接复用，不再重新训练以节省时间。
# 如果你希望完全独立运行 Part 2，取消下面注释即可重新训练：
# set_random_seeds(seed_value=SEED_BN, device=device)
# model_vgg_a_2 = VGG_A()
# optimizer_vgg_2 = torch.optim.Adam(model_vgg_a_2.parameters(), lr=BN_LR)
# criterion_ce = nn.CrossEntropyLoss()
# vgg_loss_2, vgg_train_acc_2, vgg_val_acc_2, vgg_step_losses_2, vgg_grads_norms_2 = train(
#     model_vgg_a_2, optimizer_vgg_2, criterion_ce,
#     train_loader, val_loader, epochs_n=EPO_BN
# )
# 直接复用 Part 1 已训练好的 VGG_A 数据：
vgg_loss_2 = train_loss
vgg_train_acc_2 = train_acc
vgg_val_acc_2 = val_acc
vgg_grads_norms_2 = step_grads  # list[list[float]]: 每个 epoch 一个 list of step grads
print(f"Reusing VGG_A results from Part 1: best val_acc={max(vgg_val_acc_2):.4f}, "
      f"params={get_number_of_parameters(VGG_A()):,}")

# --- Train VGG_A_BatchNorm ---
set_random_seeds(seed_value=SEED_BN, device=device)
model_vgg_bn_2 = VGG_A_BatchNorm()
print(f"VGG_A_BatchNorm parameters: {get_number_of_parameters(model_vgg_bn_2):,}")
optimizer_bn_2 = torch.optim.Adam(model_vgg_bn_2.parameters(), lr=BN_LR)
criterion_ce_2 = nn.CrossEntropyLoss()
bn_loss_2, bn_train_acc_2, bn_val_acc_2, bn_step_losses_2, bn_grads_norms_2 = train(
    model_vgg_bn_2, optimizer_bn_2, criterion_ce_2,
    train_loader, val_loader, epochs_n=EPO_BN
)

# --- Plot VGG_A vs VGG_A_BatchNorm comparison ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# (a) Training Loss
axes[0].plot(vgg_loss_2, label='VGG_A (no BN)', linewidth=1.2)
axes[0].plot(bn_loss_2, label='VGG_A + BatchNorm', linewidth=1.2)
axes[0].set_title('Training Loss: VGG_A vs VGG_A_BatchNorm')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# (b) Training Accuracy
axes[1].plot(vgg_train_acc_2, label='VGG_A (no BN)', linewidth=1.2)
axes[1].plot(bn_train_acc_2, label='VGG_A + BatchNorm', linewidth=1.2)
axes[1].set_title('Training Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# (c) Validation Accuracy
axes[2].plot(vgg_val_acc_2, label='VGG_A (no BN)', linewidth=1.2)
axes[2].plot(bn_val_acc_2, label='VGG_A + BatchNorm', linewidth=1.2)
axes[2].set_title('Validation Accuracy')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Accuracy')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
vgg_vs_bn_path = os.path.join(figures_path, 'vgg_vs_bn_comparison.png')
plt.savefig(vgg_vs_bn_path, dpi=150)
plt.close()
print(f"[INFO] VGG vs BN comparison figure saved to {vgg_vs_bn_path}")

# --- Save comparison table ---
comparison_path = os.path.join(results_path, 'vgg_vs_bn.txt')
with open(comparison_path, 'w') as f:
    f.write("Model\tParams\tBest Train Acc\tBest Val Acc\tFinal Train Loss\tBest Epoch\n")
    f.write(f"VGG_A\t{get_number_of_parameters(VGG_A()):,}\t"
            f"{max(vgg_train_acc_2):.6f}\t{max(vgg_val_acc_2):.6f}\t"
            f"{vgg_loss_2[-1]:.6f}\t"
            f"{vgg_val_acc_2.index(max(vgg_val_acc_2)) + 1}\n")
    f.write(f"VGG_A_BatchNorm\t{get_number_of_parameters(model_vgg_bn_2):,}\t"
            f"{max(bn_train_acc_2):.6f}\t{max(bn_val_acc_2):.6f}\t"
            f"{bn_loss_2[-1]:.6f}\t"
            f"{bn_val_acc_2.index(max(bn_val_acc_2)) + 1}\n")
print(f"[INFO] VGG vs BN comparison table saved to {comparison_path}")


# ---------------------------------------------------------------------------
# ## 2.3.1 Loss Landscape: VGG_A vs VGG_A_BatchNorm
# ---------------------------------------------------------------------------
# 算法原理：
#   不同学习率 → 参数空间中沿不同轨迹更新 → 在 loss landscape 上采样多条路径。
#   对每个训练 step t：
#     max_curve[t] = max{ loss_lr0[t], loss_lr1[t], ... }
#     min_curve[t] = min{ loss_lr0[t], loss_lr1[t], ... }
#   包络宽度 = max_curve[t] - min_curve[t] 反映 landscape 的平坦度：
#     - 窄 → 不同 LR 探索到相似的 loss 值 → 地形平坦 → 对超参数鲁棒
#     - 宽 → 不同 LR 探索到迥异的 loss 值 → 地形崎岖 → 对超参数敏感
#
#   BN 的 reparameterization 使每层输出分布归一化，等价于在 loss landscape
#   上施加平滑约束，使得优化曲面更接近凸函数。因此：
#     - BN 模型的包络应显著窄于无 BN 模型
#     - BN 模型能容忍更大的学习率
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("Part 2.3.1: Loss Landscape — VGG_A vs VGG_A_BatchNorm")
print("=" * 60)

learning_rates_2 = [1e-3, 2e-3, 1e-4, 5e-4]

# --- VGG_A loss landscape (复用 Part 1 结果) ---
# Part 1 的 max_curve / min_curve / all_loss_curves 变量直接可用
vgg_max_curve_2 = max_curve
vgg_min_curve_2 = min_curve
print(f"Reusing VGG_A loss landscape from Part 1: "
      f"max_curve len={len(vgg_max_curve_2)}, min_curve len={len(vgg_min_curve_2)}")

# --- VGG_A_BatchNorm loss landscape ---
bn_loss_save_dir = os.path.join(results_path, 'loss_curves_bn')
os.makedirs(bn_loss_save_dir, exist_ok=True)
bn_all_curves_2 = []  # 每个元素是一条展平的 step-level loss 序列

for lr in learning_rates_2:
    set_random_seeds(seed_value=SEED_BN, device=device)
    model_bn_ls = VGG_A_BatchNorm()
    optimizer_bn_ls = torch.optim.Adam(model_bn_ls.parameters(), lr=lr)
    criterion_ls = nn.CrossEntropyLoss()
    bn_ls_loss, bn_ls_train_acc, bn_ls_val_acc, bn_ls_step_losses, _ = train(
        model_bn_ls, optimizer_bn_ls, criterion_ls,
        train_loader, val_loader, epochs_n=EPO_BN
    )
    # 展平: list[list[float]] → list[float]
    flat_bn = [v for epoch_losses in bn_ls_step_losses for v in epoch_losses]
    bn_all_curves_2.append(flat_bn)
    np.savetxt(os.path.join(bn_loss_save_dir, f'bn_loss_lr_{lr}.txt'),
               flat_bn, fmt='%.6f')
    print(f"BN LR={lr}: collected {len(flat_bn)} steps of loss values")

# 对齐所有 BN 曲线到最短长度，计算包络
bn_min_len_2 = min(len(c) for c in bn_all_curves_2)
bn_max_curve_2 = []
bn_min_curve_2 = []
for t in range(bn_min_len_2):
    step_vals = [c[t] for c in bn_all_curves_2]
    bn_max_curve_2.append(max(step_vals))
    bn_min_curve_2.append(min(step_vals))
print(f"BN min/max curve computed: length={len(bn_min_curve_2)}")

# --- Plot: VGG_A vs VGG_A_BatchNorm side-by-side ---
common_len = min(len(vgg_max_curve_2), len(bn_max_curve_2))
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# VGG_A (no BN)
steps_a = range(len(vgg_max_curve_2))
axes[0].plot(steps_a, vgg_max_curve_2, 'r-', linewidth=0.8, alpha=0.8, label='Max Loss')
axes[0].plot(steps_a, vgg_min_curve_2, 'b-', linewidth=0.8, alpha=0.8, label='Min Loss')
axes[0].fill_between(steps_a, vgg_min_curve_2, vgg_max_curve_2,
                     alpha=0.3, color='purple', label='Loss Envelope')
env_vgg = np.mean(np.array(vgg_max_curve_2[:common_len]) -
                  np.array(vgg_min_curve_2[:common_len]))
axes[0].set_title(f'VGG_A (no BN)\nMean Envelope Width = {env_vgg:.4f}')
axes[0].set_xlabel('Training Step')
axes[0].set_ylabel('Loss')
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)

# VGG_A_BatchNorm
steps_bn = range(len(bn_max_curve_2))
axes[1].plot(steps_bn, bn_max_curve_2, 'r-', linewidth=0.8, alpha=0.8, label='Max Loss')
axes[1].plot(steps_bn, bn_min_curve_2, 'b-', linewidth=0.8, alpha=0.8, label='Min Loss')
axes[1].fill_between(steps_bn, bn_min_curve_2, bn_max_curve_2,
                     alpha=0.3, color='green', label='Loss Envelope')
env_bn = np.mean(np.array(bn_max_curve_2[:common_len]) -
                 np.array(bn_min_curve_2[:common_len]))
axes[1].set_title(f'VGG_A + BatchNorm\nMean Envelope Width = {env_bn:.4f}')
axes[1].set_xlabel('Training Step')
axes[1].set_ylabel('Loss')
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
ll_side_path = os.path.join(figures_path, 'loss_landscape_vgg_vs_bn.png')
plt.savefig(ll_side_path, dpi=150)
plt.close()
print(f"[INFO] Side-by-side loss landscape saved to {ll_side_path}")

# --- Overlay Plot: 两个模型的包络叠放在同一图上 ---
plt.figure(figsize=(12, 6))

# VGG_A envelope (red)
plt.fill_between(range(common_len),
                 vgg_min_curve_2[:common_len],
                 vgg_max_curve_2[:common_len],
                 alpha=0.12, color='red', label='VGG_A Envelope')
plt.plot(range(common_len), vgg_max_curve_2[:common_len],
         'r-', linewidth=0.6, alpha=0.5)
plt.plot(range(common_len), vgg_min_curve_2[:common_len],
         'r-', linewidth=0.6, alpha=0.5)

# BN envelope (blue)
plt.fill_between(range(common_len),
                 bn_min_curve_2[:common_len],
                 bn_max_curve_2[:common_len],
                 alpha=0.12, color='blue', label='VGG_A+BN Envelope')
plt.plot(range(common_len), bn_max_curve_2[:common_len],
         'b-', linewidth=0.6, alpha=0.5)
plt.plot(range(common_len), bn_min_curve_2[:common_len],
         'b-', linewidth=0.6, alpha=0.5)

plt.title(f'Loss Landscape Comparison — Overlay\n'
          f'VGG_A envelope width = {env_vgg:.4f}  |  '
          f'VGG_A+BN envelope width = {env_bn:.4f}')
plt.xlabel('Training Step')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)
overlay_path = os.path.join(figures_path, 'loss_landscape_overlay.png')
plt.savefig(overlay_path, dpi=150)
plt.close()
print(f"[INFO] Overlay loss landscape saved to {overlay_path}")

# --- Save numerical comparison ---
env_vgg_arr = np.array(vgg_max_curve_2[:common_len]) - np.array(vgg_min_curve_2[:common_len])
env_bn_arr = np.array(bn_max_curve_2[:common_len]) - np.array(bn_min_curve_2[:common_len])
ll_compare_path = os.path.join(results_path, 'loss_landscape_comparison.txt')
with open(ll_compare_path, 'w') as f:
    f.write("Model\tMean Envelope Width\tMax Envelope Width\tMin Envelope Width\t"
            "Std Envelope Width\n")
    f.write(f"VGG_A\t{np.mean(env_vgg_arr):.6f}\t{np.max(env_vgg_arr):.6f}\t"
            f"{np.min(env_vgg_arr):.6f}\t{np.std(env_vgg_arr):.6f}\n")
    f.write(f"VGG_A_BatchNorm\t{np.mean(env_bn_arr):.6f}\t{np.max(env_bn_arr):.6f}\t"
            f"{np.min(env_bn_arr):.6f}\t{np.std(env_bn_arr):.6f}\n")
    f.write(f"\nEnvelope width reduction: "
            f"{(1 - np.mean(env_bn_arr) / np.mean(env_vgg_arr)) * 100:.2f}%\n")
print(f"[INFO] Loss landscape comparison table saved to {ll_compare_path}")


# ---------------------------------------------------------------------------
# ## 2.3.2 Gradient Predictiveness
# ---------------------------------------------------------------------------
# 算法原理：
#   "Gradient Predictiveness" 衡量当前梯度在多大程度上能预测下一步的梯度。
#   量化方法：计算相邻步梯度范数的 Pearson 相关系数：
#     predictiveness = corr(||g_t||, ||g_{t+1}||)
#   - 高相关 → 梯度变化平滑、可预测 → loss landscape 平坦
#   - 低相关 → 梯度剧烈波动、不可预测 → loss landscape 崎岖
#
#   补充指标：
#   - Gradient Variance: 梯度范数的方差 → 越小越稳定
#   - 移动平均平滑后的梯度曲线 → 可视化趋势
#
#   记录位置：在 train() 第 142 行，每步记录 classifier[-1].weight.grad.norm()
#   VGG_A 和 VGG_A_BatchNorm 的 classifier 结构相同，可公平比较。
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("Part 2.3.2: Gradient Predictiveness")
print("=" * 60)

# 展平梯度列表: list[list[float]] → list[float]
vgg_grads_flat_2 = [g for epoch_grads in vgg_grads_norms_2 for g in epoch_grads]
bn_grads_flat_2 = [g for epoch_grads in bn_grads_norms_2 for g in epoch_grads]

# 对齐到共同长度
grad_common = min(len(vgg_grads_flat_2), len(bn_grads_flat_2))
vgg_grads_flat_2 = vgg_grads_flat_2[:grad_common]
bn_grads_flat_2 = bn_grads_flat_2[:grad_common]

# --- Plot gradient norm comparison ---
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# 原始梯度范数
axes[0].plot(vgg_grads_flat_2, linewidth=0.4, alpha=0.7, label='VGG_A (no BN)')
axes[0].plot(bn_grads_flat_2, linewidth=0.4, alpha=0.7, label='VGG_A + BatchNorm')
axes[0].set_title('Gradient Norm of Last Classifier Layer (Raw)')
axes[0].set_xlabel('Training Step')
axes[0].set_ylabel('Gradient Norm')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 移动平均平滑 (window=50 steps ≈ 0.4 epoch)
WINDOW = 50
vgg_smooth_2 = np.convolve(vgg_grads_flat_2, np.ones(WINDOW) / WINDOW, mode='valid')
bn_smooth_2 = np.convolve(bn_grads_flat_2, np.ones(WINDOW) / WINDOW, mode='valid')
axes[1].plot(vgg_smooth_2, linewidth=1.2, label='VGG_A (no BN, smoothed)')
axes[1].plot(bn_smooth_2, linewidth=1.2, label='VGG_A + BN (smoothed)')
axes[1].set_title(f'Gradient Norm (Moving Avg, window={WINDOW})')
axes[1].set_xlabel('Training Step')
axes[1].set_ylabel('Gradient Norm')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
grad_norm_path = os.path.join(figures_path, 'gradient_norm_vgg_vs_bn.png')
plt.savefig(grad_norm_path, dpi=150)
plt.close()
print(f"[INFO] Gradient norm comparison saved to {grad_norm_path}")

# --- Gradient Predictiveness 量化 ---
# Pearson 相关系数: cov(g_t, g_{t+1}) / (σ_{g_t} · σ_{g_{t+1}})
vgg_grad_corr_2 = np.corrcoef(vgg_grads_flat_2[:-1], vgg_grads_flat_2[1:])[0, 1]
bn_grad_corr_2 = np.corrcoef(bn_grads_flat_2[:-1], bn_grads_flat_2[1:])[0, 1]

# 梯度方差
vgg_grad_var_2 = np.var(vgg_grads_flat_2)
bn_grad_var_2 = np.var(bn_grads_flat_2)

# 梯度均值
vgg_grad_mean_2 = np.mean(vgg_grads_flat_2)
bn_grad_mean_2 = np.mean(bn_grads_flat_2)

print(f"VGG_A     : predictiveness (corr)={vgg_grad_corr_2:.4f}, "
      f"variance={vgg_grad_var_2:.6f}, mean={vgg_grad_mean_2:.4f}")
print(f"VGG_A+BN  : predictiveness (corr)={bn_grad_corr_2:.4f}, "
      f"variance={bn_grad_var_2:.6f}, mean={bn_grad_mean_2:.4f}")


# ---------------------------------------------------------------------------
# ## 2.3.3 Maximum Gradient Difference
# ---------------------------------------------------------------------------
# 算法原理：
#   计算相邻训练步骤间梯度范数的绝对变化量：
#     Δ[t] = | ||g_{t+1}|| - ||g_t|| |
#   如果 loss landscape 平坦，相邻步参数更新方向相近 → Δ 小
#   如果 landscape 凹凸不平，参数更新方向剧烈变化 → Δ 大
#
# 分析维度：
#   - Max Δ:    整个训练过程中最剧烈的梯度跳跃（worst-case 稳定性）
#   - Mean Δ:   平均梯度变化幅度（整体平滑度）
#   - Std Δ:    梯度变化的波动程度（一致性）
#   - Δ 分布:   直方图对比，看 BN 是否将分布压缩到更小的值域
#
# 预期结果：BN 模型在所有指标上均低于无 BN 模型，
#   因为 BN 的标准化使每层输出分布可控 → 梯度不会因参数微小变化而剧烈波动。
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("Part 2.3.3: Maximum Gradient Difference")
print("=" * 60)

# 计算相邻梯度差异
vgg_grad_diff_2 = np.abs(np.diff(vgg_grads_flat_2))
bn_grad_diff_2 = np.abs(np.diff(bn_grads_flat_2))

# --- Plot gradient differences ---
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].plot(vgg_grad_diff_2, linewidth=0.3, alpha=0.6, color='red')
axes[0].set_title(f'Adjacent Gradient Difference — VGG_A\n'
                  f'Max={np.max(vgg_grad_diff_2):.4f}, Mean={np.mean(vgg_grad_diff_2):.4f}')
axes[0].set_xlabel('Training Step')
axes[0].set_ylabel('| ||grad[t+1]|| - ||grad[t]|| |')
axes[0].grid(True, alpha=0.3)

axes[1].plot(bn_grad_diff_2, linewidth=0.3, alpha=0.6, color='blue')
axes[1].set_title(f'Adjacent Gradient Difference — VGG_A + BN\n'
                  f'Max={np.max(bn_grad_diff_2):.4f}, Mean={np.mean(bn_grad_diff_2):.4f}')
axes[1].set_xlabel('Training Step')
axes[1].set_ylabel('| ||grad[t+1]|| - ||grad[t]|| |')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
grad_diff_path = os.path.join(figures_path, 'gradient_difference_vgg_vs_bn.png')
plt.savefig(grad_diff_path, dpi=150)
plt.close()
print(f"[INFO] Gradient difference plot saved to {grad_diff_path}")

# --- Histogram: 梯度差异分布对比 ---
plt.figure(figsize=(10, 5))
# 使用共同的 bins 范围确保公平对比
common_max = max(np.max(vgg_grad_diff_2), np.max(bn_grad_diff_2))
bins = np.linspace(0, common_max, 120)
plt.hist(vgg_grad_diff_2, bins=bins, alpha=0.5, density=True,
         color='red', label=f'VGG_A (mean={np.mean(vgg_grad_diff_2):.4f})')
plt.hist(bn_grad_diff_2, bins=bins, alpha=0.5, density=True,
         color='blue', label=f'VGG_A + BN (mean={np.mean(bn_grad_diff_2):.4f})')
plt.title('Distribution of Adjacent Gradient Differences')
plt.xlabel('| ||grad[t+1]|| - ||grad[t]|| |')
plt.ylabel('Density')
plt.legend()
plt.grid(True, alpha=0.3)
grad_hist_path = os.path.join(figures_path, 'gradient_difference_histogram.png')
plt.savefig(grad_hist_path, dpi=150)
plt.close()
print(f"[INFO] Gradient difference histogram saved to {grad_hist_path}")

# --- Save comprehensive gradient comparison table ---
grad_compare_path = os.path.join(results_path, 'gradient_comparison.txt')
with open(grad_compare_path, 'w') as f:
    f.write("Model\tGrad Predictiveness (corr)\t"
            "Grad Variance\tGrad Mean\t"
            "Max Δ\tMean Δ\tStd Δ\n")
    f.write(f"VGG_A\t{vgg_grad_corr_2:.6f}\t"
            f"{vgg_grad_var_2:.6f}\t{vgg_grad_mean_2:.6f}\t"
            f"{np.max(vgg_grad_diff_2):.6f}\t{np.mean(vgg_grad_diff_2):.6f}\t"
            f"{np.std(vgg_grad_diff_2):.6f}\n")
    f.write(f"VGG_A_BatchNorm\t{bn_grad_corr_2:.6f}\t"
            f"{bn_grad_var_2:.6f}\t{bn_grad_mean_2:.6f}\t"
            f"{np.max(bn_grad_diff_2):.6f}\t{np.mean(bn_grad_diff_2):.6f}\t"
            f"{np.std(bn_grad_diff_2):.6f}\n")
    f.write(f"\nΔ reduction (max):  {(1 - np.max(bn_grad_diff_2) / np.max(vgg_grad_diff_2)) * 100:.2f}%\n")
    f.write(f"Δ reduction (mean): {(1 - np.mean(bn_grad_diff_2) / np.mean(vgg_grad_diff_2)) * 100:.2f}%\n")
print(f"[INFO] Gradient comparison table saved to {grad_compare_path}")


# ---------------------------------------------------------------------------
# Part 2 — 输出汇总
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Part 2 Complete — BN Analysis Summary")
print("=" * 60)
print(f"  [2.2]   VGG vs BN training comparison:   {vgg_vs_bn_path}")
print(f"  [2.2]   Numerical table:                  {comparison_path}")
print(f"  [2.3.1] BN Loss Landscape (side-by-side): {ll_side_path}")
print(f"  [2.3.1] Loss Landscape (overlay):         {overlay_path}")
print(f"  [2.3.1] Numerical table:                  {ll_compare_path}")
print(f"  [2.3.2] Gradient Norm plot:               {grad_norm_path}")
print(f"  [2.3.3] Gradient Difference plot:         {grad_diff_path}")
print(f"  [2.3.3] Gradient Difference histogram:    {grad_hist_path}")
print(f"  [2.3.3] Numerical table:                  {grad_compare_path}")
print("=" * 60)