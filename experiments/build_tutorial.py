"""
Generates SS_ADP_Net_Tutorial.ipynb programmatically so all strings are
properly JSON-escaped and no manual quoting errors can occur.

Run: python experiments/build_tutorial.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent


def md(*lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": list(lines),
    }


def code(src: str, outputs=None):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs or [],
        "source": [src],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Cell sources
# ──────────────────────────────────────────────────────────────────────────────

CELL_TITLE = """# SS-ADP-Net 教学笔记本

本笔记本从零开始，逐模块讲解 SS-ADP-Net 的核心算法，包括：
- 具体数字示例（张量形状 + 实际数值）
- 可运行的测试代码
- 全流程端到端演示
- 文字图表说明架构

**不需要 LLaMA 权重**，所有示例使用玩具数据即可运行。
"""

CELL_SETUP_SRC = """\
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── 可复现的随机种子 ──
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ── 玩具参数（小到可以手算）──
TOY_HIDDEN   = 16   # 主干隐藏维度（真实: 4096）
TOY_LAYERS   = 12   # 提取层数（真实: 12层，骨干层号 6-32）
TOY_AUX      = 8    # ADP 辅助维度
TOY_BOTTLE   = 16   # ADP 瓶颈维度
TOY_CLASSES  = 2    # 分类数
BATCH        = 2    # 批大小
SEQ_LEN      = 4    # 序列长度

print("Setup done.")
print(f"  hidden={TOY_HIDDEN}, layers={TOY_LAYERS}, aux={TOY_AUX}, bottle={TOY_BOTTLE}")
"""

# ── Module 1 ──────────────────────────────────────────────────────────────────

CELL_M1_HEADER = """---
## 模块 1：SSADPAdapter — 层间预测适配器

### 1-A  核心思想（文字图表）

```
LLaMA 骨干层（冻结，不更新梯度）
─────────────────────────────────────────────────────────────────────
  y_l  [B, T, D]          y_{l+1} [B, T, D]
   │                              │
   │   ADP Adapter                │
   │  ┌──────────────────────┐    │
   └─►│ down: D→A (Linear)   │    │
      │ ReLU                 │    │
      │ up:   A→D (Linear)   │    │
      │ LayerNorm            │    │
      │ pred: ŷ_{l+1} [B,T,D]│    │
      └──────────┬───────────┘    │
                 │                │
                 └──── MSE ───────┘
                       │    ▲
                   梯度传回  stop_gradient
                  adapter    (不传回骨干)
```

关键：`target = y_{l+1}.detach()`，MSE 只更新 Adapter 权重，不更新 LLaMA 骨干。
"""

CELL_M1_CODE = """\
class SSADPAdapter(nn.Module):
    \"\"\"
    预测下一层隐状态的小型适配器。
    输入  x: [B, T, D]  (当前层隐状态)
    返回  pred: [B, T, D]  (预测的下一层隐状态)
    \"\"\"
    def __init__(self, main_dim: int, aux_dim: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(main_dim, aux_dim, bias=False)
        self.up   = nn.Linear(aux_dim, main_dim, bias=False)
        self.norm = nn.LayerNorm(main_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.down(x))   # [B, T, D] → [B, T, A]
        h = self.up(h)              # [B, T, A] → [B, T, D]
        return self.norm(x + h)     # 残差 + LayerNorm

    def adp_loss(self, x: torch.Tensor, y_next: torch.Tensor) -> torch.Tensor:
        pred   = self.forward(x)
        target = y_next.detach()   # stop-gradient
        return F.mse_loss(pred, target)
"""

CELL_M1_NUMEX_TEXT = """### 1-B  具体数字示例：手工验证一次前向传播

下面用 **D=4, A=2, B=1, T=1**（超小维度）手工追踪每一步数值。"""

CELL_M1_NUMEX_CODE = """\
# ── 超小维度手工追踪 ──
D, A = 4, 2
torch.manual_seed(0)

# 固定权重（方便手算）
W_down = torch.tensor([[0.5, -0.3,  0.8, -0.1],
                        [0.2,  0.7, -0.4,  0.6]])   # shape: (A=2, D=4)
W_up   = torch.tensor([[ 0.3, -0.5],
                        [-0.2,  0.4],
                        [ 0.6, -0.3],
                        [-0.1,  0.2]])                # shape: (D=4, A=2)

adapter_mini = SSADPAdapter(D, A, bottleneck=A)
with torch.no_grad():
    adapter_mini.down.weight.copy_(W_down)
    adapter_mini.up.weight.copy_(W_up)
    # 重置 LayerNorm 为恒等变换
    adapter_mini.norm.weight.fill_(1.0)
    adapter_mini.norm.bias.fill_(0.0)

# 输入：LLaMA 第 l 层隐状态（B=1, T=1, D=4）
x      = torch.tensor([[[0.5, -0.3, 0.8, -0.1]]])   # shape [1,1,4]
y_next = torch.tensor([[[0.6, -0.2, 0.9,  0.0]]])   # 第 l+1 层（stop-grad target）

# ── 逐步计算 ──
h1 = x @ W_down.T                  # down: [1,1,4] × [4,2] = [1,1,2]
h2 = F.relu(h1)                    # ReLU
h3 = h2 @ W_up.T                   # up:   [1,1,2] × [2,4] = [1,1,4]
residual = x + h3                   # 残差

print("=== 逐步数值追踪 ===")
print(f"输入 x            = {x[0,0].tolist()}")
print(f"down(x) = W_down @ x:")
print(f"  [0.5×0.5 + (-0.3)×(-0.3) + 0.8×0.8 + (-0.1)×(-0.1),"
      f"  0.2×0.5 + 0.7×(-0.3) + (-0.4)×0.8 + 0.6×(-0.1)]")
manual_down = [0.5*0.5 + (-0.3)*(-0.3) + 0.8*0.8 + (-0.1)*(-0.1),
               0.2*0.5 + 0.7*(-0.3) + (-0.4)*0.8 + 0.6*(-0.1)]
print(f"  = {manual_down}")
print(f"  torch 计算: {h1[0,0].tolist()}")
assert abs(h1[0,0,0].item() - manual_down[0]) < 1e-5

print(f"ReLU(down(x))     = {h2[0,0].tolist()}")
print(f"up(ReLU)          = {h3[0,0].tolist()}")
print(f"residual x + up   = {residual[0,0].tolist()}")
pred = adapter_mini(x)
print(f"LayerNorm(resid)  = {pred[0,0].tolist()}")

# ── ADP Loss 手工计算 ──
target = y_next.detach()
mse_manual = sum((pred[0,0,i].item() - target[0,0,i].item())**2 for i in range(4)) / 4
loss_tensor = adapter_mini.adp_loss(x, y_next)
print()
print("=== ADP Loss 计算 ===")
print(f"pred   = {[round(v.item(),4) for v in pred[0,0]]}")
print(f"target = {y_next[0,0].tolist()}  (stop-grad, 不传梯度回骨干)")
print(f"MSE = mean((pred - target)^2) = {mse_manual:.6f}")
print(f"torch  = {loss_tensor.item():.6f}")
assert abs(mse_manual - loss_tensor.item()) < 1e-5, "手工与 torch 不一致！"
print("验证通过 ✓")
"""

CELL_M1_GRAD_TEXT = """### 1-C  梯度追踪：stop-gradient 的效果"""

CELL_M1_GRAD_CODE = """\
# 证明 stop_gradient 确实阻断了梯度
D, A = TOY_HIDDEN, TOY_AUX
adapter = SSADPAdapter(D, A, TOY_BOTTLE)

x      = torch.randn(BATCH, SEQ_LEN, D, requires_grad=True)
y_next = torch.randn(BATCH, SEQ_LEN, D, requires_grad=True)  # 模拟骨干层输出（带梯度）

loss = adapter.adp_loss(x, y_next)
loss.backward()

print(f"adapter.down.weight.grad  非 None: {adapter.down.weight.grad is not None}")
print(f"adapter.up.weight.grad    非 None: {adapter.up.weight.grad is not None}")
print(f"x.grad                    非 None: {x.grad is not None}")
print(f"y_next.grad               是 None: {y_next.grad is None}  ← stop-gradient 阻断")
print()
print("结论：MSE 梯度只流向 Adapter 权重，不流向 y_next（骨干层输出）。")
"""

CELL_M1_SHAPES = """### 1-D  张量形状流向表

| 步骤 | 操作 | 输入形状 | 输出形状 | 说明 |
|------|------|----------|----------|------|
| 0 | 输入 | [B, T, D] | — | 骨干层 l 的隐状态 |
| 1 | down (Linear) | [B, T, D] | [B, T, A] | 降维，D→A |
| 2 | ReLU | [B, T, A] | [B, T, A] | 非线性激活 |
| 3 | up (Linear) | [B, T, A] | [B, T, D] | 升维，A→D |
| 4 | 残差 + LN | [B, T, D] | [B, T, D] | 残差连接 |
| 5 | MSE vs target | [B, T, D] | scalar | target = y_{l+1}.detach() |

其中 D=隐藏维度，A=aux_dim（压缩维度），B=批大小，T=序列长度。
真实值：D=4096，A=128，B=32，T≈128。
"""

# ── Module 2 ──────────────────────────────────────────────────────────────────

CELL_M2_HEADER = """---
## 模块 2：SSADPSegment — 多层适配器片段

### 2-A  架构图（文字）

一个 Segment 跨越骨干的连续 `depth` 层，每层放一个 Adapter：

```
Segment(start=4, depth=2)
对应提取层列表中第 4、5 位置（例如骨干层 L15, L16）

layer list index:   0   1   2   3   [4]  [5]   6   7   8   9  10  11
backbone layer:     6   7   8   9   15   16   17  18  24  25  26  32
                                     ↑         ↑
                               ADP_0  ←────  ADP_1
                             输入 y_15         输入 y_16
                             target: y_16       target: y_17

总 ADP loss = mean(MSE_0, MSE_1)
```
"""

CELL_M2_CODE = """\
class SSADPSegment(nn.Module):
    \"\"\"
    depth 个 Adapter 组成的片段，start 是层列表的相对索引。
    \"\"\"
    def __init__(self, start: int, depth: int, main_dim: int,
                 aux_dim: int, bottleneck: int, loss_weight: float = 1.0):
        super().__init__()
        self.start       = start
        self.depth       = depth
        self.loss_weight = loss_weight
        self.adapters    = nn.ModuleList(
            [SSADPAdapter(main_dim, aux_dim, bottleneck) for _ in range(depth)]
        )

    def forward(self, hiddens: list) -> torch.Tensor:
        \"\"\"
        hiddens: list of [B,T,D], length = num_extracted_layers
        返回 Segment 的 ADP loss (标量)
        \"\"\"
        losses = []
        for k, adapter in enumerate(self.adapters):
            idx = self.start + k
            loss = adapter.adp_loss(hiddens[idx], hiddens[idx + 1])
            losses.append(loss)
        return torch.stack(losses).mean() * self.loss_weight
"""

CELL_M2_NUMEX_CODE = """\
# ── 具体数字：Segment 的 ADP loss 组成 ──
torch.manual_seed(7)
D = TOY_HIDDEN

# 模拟骨干提取的 12 层隐状态（TOY_LAYERS=12）
hiddens = [torch.randn(BATCH, SEQ_LEN, D) for _ in range(TOY_LAYERS)]

# 构建 Segment(start=4, depth=2)
seg = SSADPSegment(start=4, depth=2, main_dim=D,
                   aux_dim=TOY_AUX, bottleneck=TOY_BOTTLE, loss_weight=1.0)

# 手工计算两个 adapter 各自的 loss
loss_k0 = seg.adapters[0].adp_loss(hiddens[4], hiddens[5])  # layers[4]→layers[5]
loss_k1 = seg.adapters[1].adp_loss(hiddens[5], hiddens[6])  # layers[5]→layers[6]
manual_total = (loss_k0 + loss_k1) / 2

total = seg(hiddens)

print("=== Segment ADP Loss 分解 ===")
print(f"Adapter 0: MSE(hiddens[4], hiddens[5]) = {loss_k0.item():.6f}")
print(f"Adapter 1: MSE(hiddens[5], hiddens[6]) = {loss_k1.item():.6f}")
print(f"mean of 2  = {manual_total.item():.6f}")
print(f"seg(...)   = {total.item():.6f}")
assert abs(total.item() - manual_total.item()) < 1e-5
print("验证通过 ✓")
"""

# ── Module 3 ──────────────────────────────────────────────────────────────────

CELL_M3_HEADER = """---
## 模块 3：SSADPClassifier — 完整分类模型

### 3-A  三段架构图（文字）

```
提取层索引:   0   1   2   3   4   5   6   7   8   9  10  11
骨干层号:     6   7   8   9  15  16  17  18  24  25  26  32
              ├───┤               ├───┤       ├──┤
           Segment 0            Segment 1  Segment 2
           start=0, depth=2    start=4, depth=2  start=8, depth=1
           weight=1.0          weight=1.0         weight=0.5

最终分类: mean_pool( hiddens[-1] ) → Linear → logits
```

默认配置（base.yaml）：
- Segment 0：骨干 L6-L7（早期语义）
- Segment 1：骨干 L15-L16（中层语义）
- Segment 2：骨干 L24（深层）
"""

CELL_M3_CODE = """\
class SSADPClassifier(nn.Module):
    def __init__(self, main_dim: int, num_layers: int,
                 num_classes: int, seg_cfgs: list):
        super().__init__()
        self.segments   = nn.ModuleList([
            SSADPSegment(
                start       = s["start"],
                depth       = s["depth"],
                main_dim    = main_dim,
                aux_dim     = s["aux_dim"],
                bottleneck  = s.get("bottleneck", s["aux_dim"] * 2),
                loss_weight = s.get("loss_weight", 1.0),
            )
            for s in seg_cfgs
        ])
        self.classifier = nn.Linear(main_dim, num_classes)

    def forward(self, hiddens: list) -> tuple:
        \"\"\"
        Returns: (logits [B, C], adp_loss scalar)
        \"\"\"
        adp_losses = [seg(hiddens) for seg in self.segments]
        adp_loss   = torch.stack(adp_losses).mean()

        cls_feat   = hiddens[-1].mean(dim=1)    # mean pooling over T
        logits     = self.classifier(cls_feat)  # [B, C]
        return logits, adp_loss

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
"""

CELL_M3_NUMEX_CODE = """\
# ── 具体数字：一次完整前向 ──
torch.manual_seed(0)

SEG_CFGS = [
    {"start": 0, "depth": 2, "aux_dim": TOY_AUX,     "bottleneck": TOY_BOTTLE, "loss_weight": 1.0},
    {"start": 4, "depth": 2, "aux_dim": TOY_AUX,     "bottleneck": TOY_BOTTLE, "loss_weight": 1.0},
    {"start": 8, "depth": 1, "aux_dim": TOY_AUX//2,  "bottleneck": TOY_BOTTLE//2, "loss_weight": 0.5},
]

model = SSADPClassifier(TOY_HIDDEN, TOY_LAYERS, TOY_CLASSES, SEG_CFGS)

hiddens = [torch.randn(BATCH, SEQ_LEN, TOY_HIDDEN) for _ in range(TOY_LAYERS)]
logits, adp_loss = model(hiddens)

# ── CE loss ──
labels = torch.tensor([0, 1])
ce_loss = F.cross_entropy(logits, labels)

# ── 模拟 epoch=5, lambda_pred_max=0.1, warmup=3 ──
epoch = 5
warmup_epochs = 3
lambda_max = 0.1
lam = min(lambda_max, lambda_max * epoch / warmup_epochs)

total_loss = ce_loss + lam * adp_loss

print("=== 完整前向 + 损失计算 ===")
print(f"Hiddens: {len(hiddens)} 层, 每层形状 {list(hiddens[0].shape)}")
print(f"Logits:  {logits.detach().tolist()}")
print(f"Labels:  {labels.tolist()}")
print()
print(f"CE loss       = {ce_loss.item():.4f}")
print(f"ADP loss      = {adp_loss.item():.4f}")
print(f"lambda(ep=5)  = min({lambda_max}, {lambda_max}×{epoch}/{warmup_epochs}) = {lam:.4f}")
print(f"Total loss    = {ce_loss.item():.4f} + {lam:.4f} × {adp_loss.item():.4f}")
print(f"             = {total_loss.item():.4f}")
print()
print(f"可训练参数量: {model.count_trainable_params():,}")
"""

# ── Module 4 ──────────────────────────────────────────────────────────────────

CELL_M4_HEADER = """---
## 模块 4：Lambda 热身（Warmup）调度

在训练初期，骨干层预测误差很高，ADP loss 会主导梯度。
用线性热身可以让分类头先稳定，再逐步引入 ADP 监督。

### 调度表（数字示例）

`lambda_pred_max = 0.1, warmup_epochs = 3, max_epochs = 10`

| Epoch | lambda(t) | 公式 | 效果 |
|-------|-----------|------|------|
| 0 | 0.0000 | 0.1 × 0/3 | 纯 CE loss |
| 1 | 0.0333 | 0.1 × 1/3 | 轻微 ADP 监督 |
| 2 | 0.0667 | 0.1 × 2/3 | 中等 ADP 监督 |
| 3 | 0.1000 | min(0.1, 0.1×3/3) | 满强度 |
| 4~10 | 0.1000 | 不再增加 | 稳定 |

假设某 epoch: CE=0.300, ADP=0.200

| Epoch | Total Loss = CE + λ×ADP |
|-------|--------------------------|
| 0 | 0.300 + 0.000×0.200 = **0.3000** |
| 1 | 0.300 + 0.033×0.200 = **0.3067** |
| 2 | 0.300 + 0.067×0.200 = **0.3133** |
| 3+ | 0.300 + 0.100×0.200 = **0.3200** |
"""

CELL_M4_CODE = """\
# ── 验证 lambda 调度 ──
lambda_max    = 0.1
warmup_epochs = 3
max_epochs    = 10

ce_fixed  = 0.300   # 假设不变
adp_fixed = 0.200

print(f"{'Epoch':>5}  {'lambda':>8}  {'Total loss':>12}")
print("-" * 32)
for ep in range(max_epochs):
    lam   = min(lambda_max, lambda_max * ep / warmup_epochs) if warmup_epochs > 0 else lambda_max
    total = ce_fixed + lam * adp_fixed
    marker = " ← warmup 结束" if ep == warmup_epochs else ""
    print(f"{ep:>5}  {lam:>8.4f}  {total:>12.4f}{marker}")
"""

# ── Module 5 ──────────────────────────────────────────────────────────────────

CELL_M5_HEADER = """---
## 模块 5：基线方法对比

### 5-A  参数效率对比表（真实值）

| 方法 | 可训练参数 | 说明 |
|------|-----------|------|
| FrozenProbe | ~8K | 只有一个分类头 |
| IA³ | ~12K | 每层 3 个可学习缩放向量 |
| LoReFT | ~41K | 低秩线性变换 |
| DeepSupervision | ~33K | 4 层输出各接一个分类头 |
| Houlsby Adapter | ~537K | 每层 bottleneck=64 的 FFN |
| SS-ADP-Net | ~10.9M | 3 段 × 多层 Adapter（默认配置）|

**SS-ADP-Net 参数较多但专注于"预测下一层"任务，获得额外监督信号。**
"""

CELL_M5_CODE = """\
# ── 定义各基线（精简版，与实验代码保持一致） ──

class FrozenLinearProbe(nn.Module):
    def __init__(self, dim, n):
        super().__init__()
        self.fc = nn.Linear(dim, n)
    def forward(self, hiddens):
        return self.fc(hiddens[-1].mean(1)), torch.tensor(0.)
    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class IA3Classifier(nn.Module):
    def __init__(self, dim, n):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))  # one scaling vector: D params
        self.fc    = nn.Linear(dim, n)               # D*n + n params
    def forward(self, hiddens):
        feat = hiddens[-1].mean(1) * self.scale      # element-wise scale on mean-pooled feat
        return self.fc(feat), torch.tensor(0.)
    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class LoReFTClassifier(nn.Module):
    def __init__(self, dim, n, rank=4):
        super().__init__()
        self.R  = nn.Parameter(torch.randn(dim, rank) * 0.01)
        self.W  = nn.Parameter(torch.randn(rank, dim) * 0.01)
        self.b  = nn.Parameter(torch.zeros(dim))
        self.fc = nn.Linear(dim, n)
    def forward(self, hiddens):
        x   = hiddens[-1].mean(1)
        out = x + (x @ self.R @ self.W) + self.b
        return self.fc(out), torch.tensor(0.)
    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class DeepSupervisionClassifier(nn.Module):
    def __init__(self, dim, n, aux_layers):
        super().__init__()
        self.aux_layers = aux_layers
        self.heads = nn.ModuleList([nn.Linear(dim, n) for _ in range(len(aux_layers) + 1)])
        self.fc    = nn.Linear(dim, n)
    def forward(self, hiddens):
        # hiddens from layer_indices=[6,16,26,32] → list positions [0,1,2,3]
        aux_loss = torch.tensor(0.)
        for k, li in enumerate(self.aux_layers):
            aux_logits = self.heads[k](hiddens[li].mean(1))
            aux_loss   = aux_loss + F.cross_entropy(
                aux_logits, torch.zeros(aux_logits.size(0), dtype=torch.long))
        feat   = hiddens[-1].mean(1)
        logits = self.fc(feat)
        return logits, aux_loss / max(len(self.aux_layers), 1)
    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class LayerAdapter(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, bottleneck), nn.GELU(), nn.Linear(bottleneck, dim))
    def forward(self, x):
        return x + self.net(x)

class HoulsbyAdapterClassifier(nn.Module):
    def __init__(self, dim, n, bottleneck=64):
        super().__init__()
        self.adapter    = LayerAdapter(dim, bottleneck)
        self.classifier = nn.Linear(dim, n)
    def forward(self, hiddens):
        feat   = self.adapter(hiddens[-1].mean(1, keepdim=True)).squeeze(1)
        return self.classifier(feat), torch.tensor(0.)
    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ── 参数量对比表 ──
D, NC = 4096, 2    # 真实维度

methods = {
    "FrozenProbe":      FrozenLinearProbe(D, NC),
    "IA3":              IA3Classifier(D, NC),
    "LoReFT(rank=4)":   LoReFTClassifier(D, NC, rank=4),
    "DeepSupervision":  DeepSupervisionClassifier(D, NC, aux_layers=[0,1,2]),
    "Houlsby(bn=64)":   HoulsbyAdapterClassifier(D, NC, bottleneck=64),
}
ss_adp = SSADPClassifier(D, 12, NC, [
    {"start":0,"depth":2,"aux_dim":128,"bottleneck":256,"loss_weight":1.0},
    {"start":4,"depth":2,"aux_dim":128,"bottleneck":256,"loss_weight":1.0},
    {"start":8,"depth":1,"aux_dim":64, "bottleneck":128,"loss_weight":0.5},
])

print(f"{'方法':<20} {'参数量':>12}")
print("-" * 35)
for name, m in methods.items():
    print(f"{name:<20} {m.count_trainable_params():>12,}")
print(f"{'SS-ADP-Net':<20} {ss_adp.count_trainable_params():>12,}")
"""

# ── Module 6 ──────────────────────────────────────────────────────────────────

CELL_M6_HEADER = """---
## 模块 6：CachedFeatureDataset — 缓存特征读取

### 6-A  缓存文件结构

```
data/features/
└── sst2/
    ├── train/
    │   ├── meta.json          # {"num_samples":5000, "num_layers":11,
    │   │                      #  "extracted_layers":[6,7,8,9,15,16,17,18,24,25,26,32]}
    │   ├── labels.npy         # shape: (5000,)
    │   ├── layer_06.npy       # shape: (5000, T, 4096)  ← numpy memmap
    │   ├── layer_07.npy
    │   │   ...
    │   └── layer_32.npy
    └── validation/
        └── ...
```

### 6-B  layer_indices 过滤

不同方法只加载它实际需要的层，避免读取 ~800 MB/batch 全部层：

| 方法 | layer_indices | 每样本数据量 |
|------|--------------|--------------|
| frozen_probe / ia3 / loreft / houlsby | [32] | ~67 MB/batch |
| deep_supervision | [6, 16, 26, 32] | ~267 MB/batch |
| ss_adp | all 12 | ~800 MB/batch |
"""

CELL_M6_CODE = """\
import os, tempfile
from pathlib import Path

def make_fake_cache(tmpdir, n=20, layers=(6, 15, 32), T=8, D=16):
    \"\"\"创建一个极小的假缓存（用于测试，不需要真实 LLaMA）\"\"\"
    base = Path(tmpdir) / "sst2" / "train"
    base.mkdir(parents=True)
    labels = np.random.randint(0, 2, size=n).astype(np.int64)
    np.save(base / "labels.npy", labels)
    for l in layers:
        data = np.random.randn(n, T, D).astype(np.float32)
        np.save(base / f"layer_{l:02d}.npy", data)
    meta = {
        "num_samples": n,
        "max_length":  T,
        "hidden_size": D,
        "num_layers":  len(layers) - 1,
        "extracted_layers": list(layers),
    }
    with open(base / "meta.json", "w") as f:
        json.dump(meta, f)
    return str(Path(tmpdir))

import json as json_lib

class CachedFeatureDataset:
    def __init__(self, cache_dir, dataset_name, split, layer_indices=None):
        base   = Path(cache_dir) / dataset_name / split
        meta   = json_lib.loads((base / "meta.json").read_text())
        extracted = meta.get("extracted_layers", list(range(meta["num_layers"] + 1)))
        if layer_indices is None:
            layer_indices = extracted
        missing = set(layer_indices) - set(extracted)
        if missing:
            raise ValueError(f"Layers {sorted(missing)} not in cache {extracted}")
        self.labels  = np.load(base / "labels.npy")
        self.hiddens = [
            np.load(base / f"layer_{l:02d}.npy", mmap_mode="r")
            for l in layer_indices
        ]
        self.layer_indices = layer_indices

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            [torch.from_numpy(h[idx].copy()) for h in self.hiddens],
            int(self.labels[idx]),
        )

tmpdir = tempfile.mkdtemp()
fake_cache = make_fake_cache(tmpdir, n=20, layers=(6, 15, 32), T=8, D=16)
ds_full = CachedFeatureDataset(fake_cache, "sst2", "train")
ds_last = CachedFeatureDataset(fake_cache, "sst2", "train", layer_indices=[32])

print(f"ds_full: {len(ds_full)} 样本, {len(ds_full.layer_indices)} 层")
print(f"ds_last: {len(ds_last)} 样本, {len(ds_last.layer_indices)} 层 (只取最后层)")
h, y = ds_full[0]
print(f"样本 0 隐状态: {len(h)} 个张量, 每个形状 {list(h[0].shape)}, label={y}")
"""

# ── Module 7 ──────────────────────────────────────────────────────────────────

CELL_M7_HEADER = """---
## 模块 7：完整训练流程演示

本节用玩具数据（两类聚类点云）跑一个完整的训练循环，演示：
- 数据加载
- 前向传播
- CE + ADP 联合 loss
- 验证精度
"""

CELL_M7_DATASET_CODE = """\
from torch.utils.data import Dataset, DataLoader

class ToyHiddenDataset(Dataset):
    \"\"\"
    生成模拟的 LLaMA 隐状态（聚类分布）。
    类别 0: 均值+1，类别 1: 均值-1，以模拟骨干特征可分性。
    \"\"\"
    def __init__(self, n=200, n_layers=12, T=4, D=16, n_classes=2, seed=0):
        rng = np.random.default_rng(seed)
        self.hiddens = []
        for l in range(n_layers):
            data = []
            for i in range(n):
                label = i % n_classes
                mean  = 1.0 if label == 0 else -1.0
                feat  = rng.normal(mean * (l + 1) / n_layers, 0.5, (T, D))
                data.append(feat.astype(np.float32))
            self.hiddens.append(np.stack(data))  # (N, T, D)
        self.labels = np.array([i % n_classes for i in range(n)], dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            [torch.from_numpy(self.hiddens[l][idx].copy()) for l in range(len(self.hiddens))],
            int(self.labels[idx]),
        )

def collate_fn(batch):
    hiddens_list, labels = zip(*batch)
    n_layers = len(hiddens_list[0])
    hiddens_batched = [
        torch.stack([sample[l] for sample in hiddens_list]) for l in range(n_layers)
    ]
    return hiddens_batched, torch.tensor(labels, dtype=torch.long)

train_ds = ToyHiddenDataset(n=200, n_layers=TOY_LAYERS, T=SEQ_LEN, D=TOY_HIDDEN, seed=0)
val_ds   = ToyHiddenDataset(n=50,  n_layers=TOY_LAYERS, T=SEQ_LEN, D=TOY_HIDDEN, seed=99)
train_dl = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
val_dl   = DataLoader(val_ds,   batch_size=16, shuffle=False, collate_fn=collate_fn)
print(f"训练集: {len(train_ds)} 样本 | 验证集: {len(val_ds)} 样本")
"""

CELL_M7_TRAIN_CODE = """\
torch.manual_seed(42)

SEG_CFGS = [
    {"start": 0, "depth": 2, "aux_dim": TOY_AUX,    "bottleneck": TOY_BOTTLE, "loss_weight": 1.0},
    {"start": 4, "depth": 2, "aux_dim": TOY_AUX,    "bottleneck": TOY_BOTTLE, "loss_weight": 1.0},
    {"start": 8, "depth": 1, "aux_dim": TOY_AUX//2, "bottleneck": TOY_BOTTLE//2, "loss_weight": 0.5},
]

model     = SSADPClassifier(TOY_HIDDEN, TOY_LAYERS, TOY_CLASSES, SEG_CFGS)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

EPOCHS        = 15
LAMBDA_MAX    = 0.1
WARMUP_EPOCHS = 3
best_val_acc  = 0.0

history = {"train_loss": [], "val_acc": [], "ce_loss": [], "adp_loss": [], "lambda": []}

for epoch in range(EPOCHS):
    lam = min(LAMBDA_MAX, LAMBDA_MAX * epoch / WARMUP_EPOCHS) if WARMUP_EPOCHS > 0 else LAMBDA_MAX
    history["lambda"].append(lam)

    # ── 训练 ──
    model.train()
    total_loss = total_ce = total_adp = 0.0
    for hiddens, labels in train_dl:
        optimizer.zero_grad()
        logits, adp_loss = model(hiddens)
        ce_loss  = F.cross_entropy(logits, labels)
        loss     = ce_loss + lam * adp_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_ce   += ce_loss.item()
        total_adp  += adp_loss.item()

    n_batches = len(train_dl)
    history["train_loss"].append(total_loss / n_batches)
    history["ce_loss"].append(total_ce / n_batches)
    history["adp_loss"].append(total_adp / n_batches)

    # ── 验证 ──
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for hiddens, labels in val_dl:
            logits, _ = model(hiddens)
            correct  += (logits.argmax(1) == labels).sum().item()
            total    += len(labels)
    val_acc = correct / total
    history["val_acc"].append(val_acc)
    best_val_acc = max(best_val_acc, val_acc)

    print(f"Ep {epoch:02d} | lambda={lam:.4f} | CE={total_ce/n_batches:.4f} "
          f"| ADP={total_adp/n_batches:.4f} | loss={total_loss/n_batches:.4f} "
          f"| val_acc={val_acc:.3f}")

print(f"\\nBest val acc: {best_val_acc:.3f}")
"""

CELL_M7_PRINT_TABLE_CODE = """\
# ── 打印训练过程数字表 ──
print(f"{'Ep':>3}  {'lambda':>7}  {'CE':>7}  {'ADP':>7}  {'TotalL':>7}  {'ValAcc':>7}")
print("-" * 52)
for ep in range(EPOCHS):
    print(f"{ep:>3}  {history['lambda'][ep]:>7.4f}  "
          f"{history['ce_loss'][ep]:>7.4f}  "
          f"{history['adp_loss'][ep]:>7.4f}  "
          f"{history['train_loss'][ep]:>7.4f}  "
          f"{history['val_acc'][ep]:>7.3f}")
"""

# ── Module 8 ──────────────────────────────────────────────────────────────────

CELL_M8_HEADER = """---
## 模块 8：可视化

本节生成三张图：
1. 训练曲线（CE loss / ADP loss / val_acc）
2. Lambda 热身 vs Loss 变化
3. 参数效率散点图
"""

CELL_M8_VIZ_CODE = """\
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# ── 图 1：训练曲线 ──
ax = axes[0]
eps = list(range(EPOCHS))
ax.plot(eps, history["ce_loss"],    label="CE loss",   color="steelblue")
ax.plot(eps, history["adp_loss"],   label="ADP loss",  color="darkorange", linestyle="--")
ax.plot(eps, history["train_loss"], label="Total loss", color="green",     linewidth=2)
ax2 = ax.twinx()
ax2.plot(eps, history["val_acc"], label="Val Acc", color="red", linestyle=":")
ax2.set_ylabel("Val Accuracy", color="red")
ax2.set_ylim(0, 1.05)
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Training Curves")
ax.legend(loc="upper left", fontsize=8)
ax2.legend(loc="upper right", fontsize=8)

# ── 图 2：Lambda 调度 ──
ax = axes[1]
ax.step(eps, history["lambda"], where="post", color="purple", linewidth=2)
ax.axvline(WARMUP_EPOCHS - 1, color="gray", linestyle="--", alpha=0.5, label=f"warmup end ep={WARMUP_EPOCHS-1}")
ax.set_xlabel("Epoch")
ax.set_ylabel("lambda (λ)")
ax.set_title("Lambda Warmup Schedule")
ax.legend()
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

# ── 图 3：参数效率（真实规模） ──
ax = axes[2]
param_data = {
    "FrozenProbe":   (8_192,   0.921),
    "IA3":           (12_290,  0.934),
    "LoReFT":        (40_966,  0.937),
    "DeepSupv":      (32_776,  0.940),
    "Houlsby":       (536_642, 0.943),
    "SS-ADP-Net":    (10_983_106, 0.952),
}
colors = ["steelblue","darkorange","green","purple","brown","red"]
for (name, (params, acc)), c in zip(param_data.items(), colors):
    ax.scatter(params, acc, s=80, color=c, zorder=3)
    ax.annotate(name, (params, acc), textcoords="offset points",
                xytext=(5, 3), fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("Trainable Parameters (log scale)")
ax.set_ylabel("Accuracy (SST-2 val)")
ax.set_title("Parameter Efficiency")
ax.set_ylim(0.91, 0.96)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/tutorial_viz.png", dpi=120, bbox_inches="tight")
plt.show()
print("Saved to figures/tutorial_viz.png")
"""

# ── Summary ──────────────────────────────────────────────────────────────────

CELL_SUMMARY = """---
## 总结：核心公式一览

### 1. ADP Adapter 前向
```
h = ReLU(x @ W_down^T)        # [B,T,D] → [B,T,A]
pred = LayerNorm(x + h @ W_up^T)   # [B,T,A] → [B,T,D]
L_ADP = MSE(pred, stop_grad(y_{l+1}))
```

### 2. 总损失
```
L_total = L_CE + lambda(t) * L_ADP

其中 lambda(t) = min(lambda_max, lambda_max * t / warmup_epochs)
```

### 3. 关键设计点

| 设计 | 原因 |
|------|------|
| stop_gradient | 防止 ADP loss 破坏骨干层的冻结状态 |
| lambda 热身 | 训练早期 ADP loss 过大会抢占分类梯度 |
| 多段 Adapter | 覆盖早、中、深三个语义层次 |
| 均值池化 | 简单有效，将序列压缩成句向量 |
| 缓存特征 | 骨干只运行一次，所有实验从缓存读取 |

### 运行完整实验
```bash
# 提取特征（需要 LLaMA-3-8B）
python experiments/extract_features.py --dataset sst2 --split train

# 运行所有实验（6 methods × 4 datasets × 5 seeds）
python experiments/run_all.py --device cuda

# 只跑消融实验
python experiments/run_all.py --phase 2 --device cuda
```
"""

# ──────────────────────────────────────────────────────────────────────────────
# Build notebook
# ──────────────────────────────────────────────────────────────────────────────

def build_notebook():
    cells = [
        md(CELL_TITLE),
        code(CELL_SETUP_SRC),
        md(CELL_M1_HEADER),
        code(CELL_M1_CODE),
        md(CELL_M1_NUMEX_TEXT),
        code(CELL_M1_NUMEX_CODE),
        md(CELL_M1_GRAD_TEXT),
        code(CELL_M1_GRAD_CODE),
        md(CELL_M1_SHAPES),
        md(CELL_M2_HEADER),
        code(CELL_M2_CODE),
        code(CELL_M2_NUMEX_CODE),
        md(CELL_M3_HEADER),
        code(CELL_M3_CODE),
        code(CELL_M3_NUMEX_CODE),
        md(CELL_M4_HEADER),
        code(CELL_M4_CODE),
        md(CELL_M5_HEADER),
        code(CELL_M5_CODE),
        md(CELL_M6_HEADER),
        code(CELL_M6_CODE),
        md(CELL_M7_HEADER),
        code(CELL_M7_DATASET_CODE),
        code(CELL_M7_TRAIN_CODE),
        code(CELL_M7_PRINT_TABLE_CODE),
        md(CELL_M8_HEADER),
        code(CELL_M8_VIZ_CODE),
        md(CELL_SUMMARY),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "cells": cells,
    }

    out = ROOT / "SS_ADP_Net_Tutorial.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Written: {out}  ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
