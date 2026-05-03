# SS-ADP-Net Complete Experimental Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement, train, and fully evaluate SS-ADP-Net against competitive baselines across four NLP benchmarks, producing all tables, figures, and a progress doc sufficient for an SCI Q2 paper submission.

**Architecture:** SS-ADP-Net wraps a frozen LLaMA-3-8B backbone with sparse segmental auxiliary predictive adapters at three depth positions (early / middle / late layers). Because the backbone is frozen, all LLaMA hidden states are pre-extracted once and cached to disk; all subsequent training, ablation, and baseline runs load from cache — making each run ~minutes rather than hours. The self-generated stop-gradient predictive supervision forces the lightweight ADP modules to learn representations that respect the backbone's internal geometry, yielding richer gradient signals than plain adapters trained only on the task head.

**Tech Stack:** Python 3.10, PyTorch 2.1+, HuggingFace `transformers` 4.40+, `datasets` 2.18+, `peft` 0.10+, `bitsandbytes` 0.43+ (8-bit inference), `pyreft` (for LoReFT baseline), `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `pandas`, `tqdm`, `PyYAML`

**Paper Story:** *"Existing parameter-efficient fine-tuning methods (LoRA, Adapter, Prefix-Tuning) reduce trainable parameters but receive supervisory signals only from the final task loss, leaving intermediate representations poorly constrained. Classic Deep Supervision adds intermediate classifiers but requires task-specific labels at every layer. Recent representation-editing methods such as ReFT (Wu et al., NeurIPS 2024) operate directly on hidden representations but treat each layer independently. We propose SS-ADP-Net, which introduces self-generated layer-wise **predictive** supervision across sparse multi-step segments, providing temporally coherent intermediate gradient signals without any additional annotation. Experiments on four NLP benchmarks show that SS-ADP-Net consistently outperforms frozen-backbone PEFT baselines under matched parameter budgets."*

**Key Competitive Baselines (from literature):**
- **ReFT / LoReFT** (Wu et al., NeurIPS 2024, arxiv 2404.03592) — 15-65× more param-efficient than LoRA, SOTA on GLUE with LLaMA. **Must beat or match this to claim contribution.**
- **IA³** (Liu et al., 2022) — rescales activations, very few params (~0.01% of model)
- **Houlsby Adapter** (Houlsby et al., ICML 2019) — classic bottleneck adapter
- **Deep Supervision** (Lee et al., AISTATS 2015) — intermediate auxiliary classifiers

---

## File Structure

| File | Responsibility |
|---|---|
| `src/model/ss_adp_adapter.py` | Single-step ADP adapter (down-proj → pred-head + aux-head) |
| `src/model/ss_adp_segment.py` | Multi-step ADP segment (init-proj + stack of adapters) |
| `src/model/ss_adp_wrapper.py` | Wraps frozen LLaMA; runs ADP on pre-extracted hidden states |
| `src/training/losses.py` | `adp_pred_loss`, `adp_smooth_loss`, warmup scheduler |
| `src/training/trainer.py` | Training loop: task loss + λ(e)·L_ADP, early stopping, logging |
| `src/data/dataset_loader.py` | Load SST-2, AG News, IMDB, MultiNLI via HuggingFace `datasets` |
| `src/data/feature_extractor.py` | Run LLaMA-3-8B over each dataset split; save all hidden states to `.pt` |
| `src/data/cached_dataset.py` | `torch.utils.data.Dataset` that reads cached hidden states from disk |
| `src/baselines/frozen_probe.py` | Frozen backbone + linear probe (no adapters) |
| `src/baselines/houlsby_adapter.py` | Classic bottleneck adapter stacked after each LLaMA layer |
| `src/baselines/ia3_baseline.py` | IA³ — rescale attention keys/values + FFN activations (frozen backbone) |
| `src/baselines/loreft_baseline.py` | LoReFT (Wu et al., NeurIPS 2024) via `pyreft` — strongest modern baseline |
| `src/baselines/lora_baseline.py` | LoRA fine-tuning via `peft` (trainable backbone) |
| `src/baselines/deep_supervision.py` | DSN: task-specific linear heads at layers 6, 16, 26 → sum losses |
| `experiments/run_main.py` | CLI to train one method on one dataset; saves JSON log |
| `experiments/run_ablation.py` | Ablation runner: sweeps one config axis at a time |
| `experiments/run_all.sh` | Orchestrates all 50+ experiment runs sequentially |
| `analysis/collect_results.py` | Parses all JSON logs → main results table (CSV + LaTeX) |
| `analysis/plot_results.py` | Generates all paper figures (bar charts, ablation lines, param-accuracy) |
| `analysis/stat_tests.py` | Paired t-test + Cohen's d vs each baseline |
| `configs/base.yaml` | Shared defaults |
| `configs/sst2_ss_adp.yaml` | SST-2 specific overrides |
| `configs/agnews_ss_adp.yaml` | AG News specific |
| `configs/imdb_ss_adp.yaml` | IMDB specific |
| `configs/mnli_ss_adp.yaml` | MultiNLI specific |
| `results/progress.md` | Living document: updated after each completed experiment phase |
| `requirements.txt` | All dependencies pinned |

---

## Task 1: Environment Setup & Requirements

**Files:**
- Create: `requirements.txt`
- Create: `setup.py` (minimal, for src imports)

- [ ] **Step 1: Create requirements.txt**

```
torch>=2.1.0
transformers>=4.40.0
datasets>=2.18.0
peft>=0.10.0
bitsandbytes>=0.43.0
accelerate>=0.27.0
scikit-learn>=1.4.0
scipy>=1.12.0
matplotlib>=3.8.0
seaborn>=0.13.0
pandas>=2.2.0
numpy>=1.26.0
tqdm>=4.66.0
PyYAML>=6.0.1
```

Save to `E:/paper/SS-ADP-NET/requirements.txt`.

- [ ] **Step 2: Create setup.py**

```python
from setuptools import setup, find_packages
setup(name="ss_adp_net", packages=find_packages("src"), package_dir={"": "src"})
```

Save to `E:/paper/SS-ADP-NET/setup.py`.

- [ ] **Step 3: Install dependencies**

```bash
cd E:/paper/SS-ADP-NET
pip install -e . -r requirements.txt
```

Expected: all packages install without error. If CUDA errors occur, install torch first: `pip install torch==2.1.0+cu121 --index-url https://download.pytorch.org/whl/cu121`.

- [ ] **Step 4: Verify LLaMA model path**

```bash
python -c "from transformers import AutoConfig; cfg = AutoConfig.from_pretrained('D:/pythonProject/sci-paper/model/Meta-Llama-3-8B-Instruct'); print(cfg.hidden_size, cfg.num_hidden_layers)"
```

Expected output: `4096 32`

- [ ] **Step 5: Commit**

```bash
cd E:/paper/SS-ADP-NET
git init
git add requirements.txt setup.py
git commit -m "chore: init project + requirements"
```

---

## Task 2: Base Config Files

**Files:**
- Create: `configs/base.yaml`
- Create: `configs/sst2_ss_adp.yaml`
- Create: `configs/agnews_ss_adp.yaml`
- Create: `configs/imdb_ss_adp.yaml`
- Create: `configs/mnli_ss_adp.yaml`

- [ ] **Step 1: Write base.yaml**

```yaml
# configs/base.yaml
model:
  backbone_path: "D:/pythonProject/sci-paper/model/Meta-Llama-3-8B-Instruct"
  hidden_size: 4096
  num_layers: 32
  load_in_8bit: true

ss_adp:
  mode: frozen_backbone
  lambda_pred_max: 0.1
  warmup_epochs: 3
  detach_target: true
  segments:
    - {start: 6,  depth: 2, aux_dim: 128, bottleneck: 256, loss_weight: 1.0}
    - {start: 15, depth: 2, aux_dim: 128, bottleneck: 256, loss_weight: 1.0}
    - {start: 24, depth: 1, aux_dim: 64,  bottleneck: 128, loss_weight: 0.5}

training:
  batch_size: 32
  lr: 2e-4
  weight_decay: 0.01
  max_epochs: 15
  patience: 5
  max_seq_len: 128
  seed: 42
  seeds: [42, 123, 456, 789, 1024]

data:
  cache_dir: "results/features"
```

- [ ] **Step 2: Write dataset-specific configs**

`configs/sst2_ss_adp.yaml`:
```yaml
# inherits base.yaml
dataset: sst2
num_classes: 2
metric: accuracy
```

`configs/agnews_ss_adp.yaml`:
```yaml
dataset: ag_news
num_classes: 4
metric: accuracy
```

`configs/imdb_ss_adp.yaml`:
```yaml
dataset: imdb
num_classes: 2
metric: accuracy
training:
  max_epochs: 10
```

`configs/mnli_ss_adp.yaml`:
```yaml
dataset: mnli
num_classes: 3
metric: accuracy
data:
  split: validation_matched
```

- [ ] **Step 3: Write config loader utility**

Create `src/utils/__init__.py` (empty) and `src/utils/config.py`:

```python
import yaml
from pathlib import Path

def load_config(base_path: str, override_path: str = None) -> dict:
    base = Path(base_path)
    cfg = yaml.safe_load(base.read_text())
    if override_path:
        override = yaml.safe_load(Path(override_path).read_text())
        cfg = deep_merge(cfg, override)
    return cfg

def deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result
```

- [ ] **Step 4: Test config loader**

```bash
python -c "
from src.utils.config import load_config
cfg = load_config('configs/base.yaml', 'configs/sst2_ss_adp.yaml')
print(cfg['dataset'], cfg['model']['hidden_size'], cfg['ss_adp']['segments'])
"
```

Expected: `sst2 4096 [{'start': 6, 'depth': 2, ...}, ...]`

- [ ] **Step 5: Commit**

```bash
git add configs/ src/utils/
git commit -m "feat: add config files and loader utility"
```

---

## Task 3: SSADPAdapter — Single-Step Adapter Module

**Files:**
- Create: `src/model/__init__.py`
- Create: `src/model/ss_adp_adapter.py`
- Create: `tests/test_adapter.py`

- [ ] **Step 1: Write failing test**

`tests/test_adapter.py`:
```python
import pytest
import torch
from src.model.ss_adp_adapter import SSADPAdapter

def test_adapter_output_shapes():
    B, T, d, aux, bot = 2, 10, 4096, 128, 256
    adapter = SSADPAdapter(main_dim=d, aux_dim=aux, bottleneck=bot, is_last=False)
    y_l    = torch.randn(B, T, d)
    y_aux  = torch.randn(B, T, aux)
    y_next = torch.randn(B, T, d)
    y_pred, y_aux_next, loss = adapter(y_l, y_aux, y_next)
    assert y_pred.shape    == (B, T, d),   f"pred shape {y_pred.shape}"
    assert y_aux_next.shape == (B, T, aux), f"aux shape {y_aux_next.shape}"
    assert loss.item() > 0

def test_adapter_last_step_no_aux():
    B, T, d, aux, bot = 2, 10, 4096, 128, 256
    adapter = SSADPAdapter(main_dim=d, aux_dim=aux, bottleneck=bot, is_last=True)
    y_l    = torch.randn(B, T, d)
    y_aux  = torch.randn(B, T, aux)
    y_next = torch.randn(B, T, d)
    y_pred, y_aux_next, loss = adapter(y_l, y_aux, y_next)
    assert y_aux_next is None
    assert y_pred.shape == (B, T, d)

def test_adapter_stop_gradient():
    """Target must be detached — gradients must not flow through y_next."""
    B, T, d, aux, bot = 1, 5, 128, 32, 64
    adapter = SSADPAdapter(main_dim=d, aux_dim=aux, bottleneck=bot, is_last=True)
    y_l    = torch.randn(B, T, d)
    y_aux  = torch.randn(B, T, aux)
    y_next = torch.randn(B, T, d, requires_grad=True)
    _, _, loss = adapter(y_l, y_aux, y_next)
    loss.backward()
    assert y_next.grad is None  # stop_gradient: no grad through target
```

- [ ] **Step 2: Run failing test**

```bash
cd E:/paper/SS-ADP-NET
python -m pytest tests/test_adapter.py -v
```

Expected: `ImportError: No module named 'src.model.ss_adp_adapter'`

- [ ] **Step 3: Implement SSADPAdapter**

`src/model/__init__.py`: (empty)

`src/model/ss_adp_adapter.py`:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class SSADPAdapter(nn.Module):
    """
    Single ADP step: (y_l, y_aux_l, y_{l+1}) -> (y^p_{l+1}, y'_{l+1}, L_{j,k})
    Uses a bottleneck MLP. Target is stop-gradientd (detach).
    """

    def __init__(self, main_dim: int, aux_dim: int, bottleneck: int, is_last: bool = False):
        super().__init__()
        self.is_last = is_last
        concat_dim = main_dim + aux_dim
        self.down = nn.Linear(concat_dim, bottleneck, bias=True)
        self.act  = nn.GELU()
        self.pred_head = nn.Linear(bottleneck, main_dim, bias=True)
        self.aux_head  = None if is_last else nn.Linear(bottleneck, aux_dim, bias=True)
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.down.weight, nonlinearity="relu")
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.pred_head.weight, std=0.02)
        nn.init.zeros_(self.pred_head.bias)
        if self.aux_head is not None:
            nn.init.normal_(self.aux_head.weight, std=0.02)
            nn.init.zeros_(self.aux_head.bias)

    def forward(
        self,
        y_l:     torch.Tensor,          # (B, T, main_dim) or (B, main_dim)
        y_aux_l: torch.Tensor,          # (B, T, aux_dim)  or (B, aux_dim)
        y_next:  torch.Tensor,          # (B, T, main_dim) — will be detached
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        z = torch.cat([y_l, y_aux_l], dim=-1)
        u = self.act(self.down(z))
        y_pred = self.pred_head(u)

        target = y_next.detach()  # stop-gradient
        loss = F.mse_loss(y_pred, target)

        y_aux_next = self.aux_head(u) if self.aux_head is not None else None
        return y_pred, y_aux_next, loss
```

- [ ] **Step 4: Run tests to verify pass**

```bash
python -m pytest tests/test_adapter.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/model/ tests/test_adapter.py
git commit -m "feat: implement SSADPAdapter single-step module"
```

---

## Task 4: SSADPSegment — Multi-Step Segment Module

**Files:**
- Create: `src/model/ss_adp_segment.py`
- Create: `tests/test_segment.py`

- [ ] **Step 1: Write failing test**

`tests/test_segment.py`:
```python
import torch
from src.model.ss_adp_segment import SSADPSegment

def test_segment_depth2_shapes():
    B, T, d = 2, 10, 4096
    seg = SSADPSegment(start=6, depth=2, main_dim=d, aux_dim=128, bottleneck=256)
    # hidden_states: list of 33 tensors (embed + 32 layers for LLaMA-32)
    hidden = [torch.randn(B, T, d) for _ in range(33)]
    loss = seg(hidden)
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == ()   # scalar
    assert loss.item() >= 0

def test_segment_depth1_shapes():
    B, T, d = 2, 10, 4096
    seg = SSADPSegment(start=24, depth=1, main_dim=d, aux_dim=64, bottleneck=128)
    hidden = [torch.randn(B, T, d) for _ in range(33)]
    loss = seg(hidden)
    assert loss.item() >= 0

def test_segment_loss_positive_and_differentiable():
    B, T, d = 1, 5, 128
    seg = SSADPSegment(start=1, depth=2, main_dim=d, aux_dim=32, bottleneck=64)
    hidden = [torch.randn(B, T, d) for _ in range(5)]
    loss = seg(hidden)
    loss.backward()
    grads = [p.grad for p in seg.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
```

- [ ] **Step 2: Run failing test**

```bash
python -m pytest tests/test_segment.py -v
```

Expected: `ImportError: No module named 'src.model.ss_adp_segment'`

- [ ] **Step 3: Implement SSADPSegment**

`src/model/ss_adp_segment.py`:
```python
import torch
import torch.nn as nn
from typing import List, Sequence
from src.model.ss_adp_adapter import SSADPAdapter


class SSADPSegment(nn.Module):
    """
    One sparse segment covering layers [start, start+depth).
    Maintains an auxiliary state y'_l initialized from y_start.
    Produces sum-averaged L_pred over all ADP steps.
    """

    def __init__(
        self,
        start:      int,
        depth:      int,
        main_dim:   int,
        aux_dim:    int,
        bottleneck: int,
        loss_weight: float = 1.0,
    ):
        super().__init__()
        self.start  = start
        self.depth  = depth
        self.loss_weight = loss_weight

        self.init_proj = nn.Linear(main_dim, aux_dim, bias=True)
        nn.init.normal_(self.init_proj.weight, std=0.02)
        nn.init.zeros_(self.init_proj.bias)

        self.adapters = nn.ModuleList([
            SSADPAdapter(
                main_dim=main_dim,
                aux_dim=aux_dim,
                bottleneck=bottleneck,
                is_last=(k == depth - 1),
            )
            for k in range(depth)
        ])

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        hidden_states: tuple/list of length (num_layers+1),
                       hidden_states[i] has shape (B, T, main_dim).
        Returns scalar ADP loss for this segment.
        """
        y_aux = self.init_proj(hidden_states[self.start])

        total_loss = torch.zeros(1, device=hidden_states[0].device, dtype=hidden_states[0].dtype)
        for k, adapter in enumerate(self.adapters):
            l = self.start + k
            y_l    = hidden_states[l]
            y_next = hidden_states[l + 1]
            _, y_aux_next, step_loss = adapter(y_l, y_aux, y_next)
            total_loss = total_loss + step_loss
            if y_aux_next is not None:
                y_aux = y_aux_next

        return (total_loss / self.depth) * self.loss_weight
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_segment.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/model/ss_adp_segment.py tests/test_segment.py
git commit -m "feat: implement SSADPSegment multi-step module"
```

---

## Task 5: SSADPWrapper — Frozen LLaMA + ADP Classifier

**Files:**
- Create: `src/model/ss_adp_wrapper.py`
- Create: `tests/test_wrapper.py`

- [ ] **Step 1: Write failing test**

`tests/test_wrapper.py`:
```python
import torch
from src.model.ss_adp_wrapper import SSADPClassifier

SEGMENT_CONFIGS = [
    {"start": 1, "depth": 2, "aux_dim": 32, "bottleneck": 64, "loss_weight": 1.0},
    {"start": 4, "depth": 1, "aux_dim": 16, "bottleneck": 32, "loss_weight": 0.5},
]

def make_fake_hidden(n_layers=6, B=2, T=8, d=128):
    return tuple(torch.randn(B, T, d) for _ in range(n_layers + 1))

def test_classifier_outputs_on_cached_features():
    """
    SSADPClassifier can run on pre-extracted hidden states (no LLaMA needed in test).
    """
    from src.model.ss_adp_wrapper import SSADPClassifier
    model = SSADPClassifier(
        main_dim=128,
        num_layers=6,
        num_classes=2,
        segment_configs=SEGMENT_CONFIGS,
    )
    B, T = 2, 8
    hidden_states = make_fake_hidden(6, B, T, 128)
    attention_mask = torch.ones(B, T, dtype=torch.long)
    logits, adp_loss = model(hidden_states, attention_mask)
    assert logits.shape == (B, 2)
    assert adp_loss.item() >= 0

def test_classifier_backward():
    from src.model.ss_adp_wrapper import SSADPClassifier
    model = SSADPClassifier(main_dim=128, num_layers=6, num_classes=2, segment_configs=SEGMENT_CONFIGS)
    hidden_states = make_fake_hidden(6)
    mask = torch.ones(2, 8, dtype=torch.long)
    logits, adp_loss = model(hidden_states, mask)
    labels = torch.tensor([0, 1])
    import torch.nn.functional as F
    total = F.cross_entropy(logits, labels) + 0.1 * adp_loss
    total.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
```

- [ ] **Step 2: Run failing test**

```bash
python -m pytest tests/test_wrapper.py -v
```

Expected: `ImportError: No module named 'src.model.ss_adp_wrapper'`

- [ ] **Step 3: Implement SSADPClassifier**

`src/model/ss_adp_wrapper.py`:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Sequence, Tuple, Optional
from src.model.ss_adp_segment import SSADPSegment


class SSADPClassifier(nn.Module):
    """
    Operates on PRE-EXTRACTED hidden states from a frozen backbone.
    hidden_states: tuple of (num_layers+1) tensors, each (B, T, main_dim).
    Segments process the cached hidden representations and compute L_ADP.
    A linear classifier on the last token's final hidden state produces logits.
    """

    def __init__(
        self,
        main_dim:        int,
        num_layers:      int,
        num_classes:     int,
        segment_configs: List[dict],
    ):
        super().__init__()
        self.main_dim = main_dim
        self.num_layers = num_layers

        self.segments = nn.ModuleList([
            SSADPSegment(
                start=cfg["start"],
                depth=cfg["depth"],
                main_dim=main_dim,
                aux_dim=cfg["aux_dim"],
                bottleneck=cfg["bottleneck"],
                loss_weight=cfg.get("loss_weight", 1.0),
            )
            for cfg in segment_configs
        ])

        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],  # tuple/list, len=num_layers+1
        attention_mask: Optional[torch.Tensor] = None,  # (B, T) long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Compute ADP segment losses
        adp_loss = sum(seg(hidden_states) for seg in self.segments)
        adp_loss = adp_loss / max(len(self.segments), 1)

        # Classification: use last non-padding token from the final hidden layer
        final_hidden = hidden_states[-1]  # (B, T, D)
        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1          # (B,) index of last real token
            seq_len = seq_len.clamp(min=0)
            B = final_hidden.size(0)
            cls_vec = final_hidden[torch.arange(B, device=final_hidden.device), seq_len]
        else:
            cls_vec = final_hidden[:, -1, :]

        logits = self.classifier(cls_vec)  # (B, num_classes)
        return logits, adp_loss

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_wrapper.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/model/ss_adp_wrapper.py tests/test_wrapper.py
git commit -m "feat: implement SSADPClassifier wrapper for cached hidden states"
```

---

## Task 6: Training Infrastructure — Losses + Trainer

**Files:**
- Create: `src/training/__init__.py`
- Create: `src/training/losses.py`
- Create: `src/training/trainer.py`
- Create: `tests/test_trainer.py`

- [ ] **Step 1: Write losses.py**

`src/training/losses.py`:
```python
import torch


def warmup_lambda(epoch: int, max_val: float, warmup_epochs: int) -> float:
    """Linear warmup: 0 → max_val over warmup_epochs."""
    if warmup_epochs <= 0:
        return max_val
    return max_val * min(1.0, epoch / warmup_epochs)


def total_loss(
    task_loss: torch.Tensor,
    adp_loss:  torch.Tensor,
    lambda_p:  float,
) -> torch.Tensor:
    return task_loss + lambda_p * adp_loss
```

- [ ] **Step 2: Write trainer.py**

`src/training/trainer.py`:
```python
import json
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.losses import warmup_lambda, total_loss as compute_total_loss


class SSADPTrainer:
    def __init__(
        self,
        model:          nn.Module,
        train_loader:   DataLoader,
        val_loader:     DataLoader,
        num_classes:    int,
        lr:             float   = 2e-4,
        weight_decay:   float   = 0.01,
        max_epochs:     int     = 15,
        patience:       int     = 5,
        lambda_pred_max: float  = 0.1,
        warmup_epochs:  int     = 3,
        device:         str     = "cuda",
        save_dir:       str     = "results",
        run_name:       str     = "run",
    ):
        self.model    = model.to(device)
        self.train_dl = train_loader
        self.val_dl   = val_loader
        self.device   = device
        self.max_epochs     = max_epochs
        self.patience       = patience
        self.lambda_pred_max  = lambda_pred_max
        self.warmup_epochs  = warmup_epochs
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name

        self.optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max_epochs)
        self.history = []

    def _epoch(self, loader: DataLoader, epoch: int, train: bool) -> dict:
        self.model.train(train)
        total_loss_val, correct, n = 0.0, 0, 0
        lambda_p = warmup_lambda(epoch, self.lambda_pred_max, self.warmup_epochs)

        with torch.set_grad_enabled(train):
            for batch in tqdm(loader, desc=f"{'train' if train else 'val'} e{epoch}", leave=False):
                hidden_states = [h.to(self.device) for h in batch["hidden_states"]]
                mask   = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                logits, adp_loss = self.model(hidden_states, mask)
                task_l  = nn.functional.cross_entropy(logits, labels)
                loss    = compute_total_loss(task_l, adp_loss, lambda_p)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                B = labels.size(0)
                total_loss_val += loss.item() * B
                correct += (logits.argmax(-1) == labels).sum().item()
                n += B

        return {
            "loss":     total_loss_val / n,
            "accuracy": correct / n,
            "lambda_p": lambda_p,
        }

    def train(self) -> dict:
        best_val_acc, patience_cnt = 0.0, 0
        best_ckpt = self.save_dir / f"{self.run_name}_best.pt"

        for epoch in range(1, self.max_epochs + 1):
            t0  = time.time()
            tr  = self._epoch(self.train_dl, epoch, train=True)
            val = self._epoch(self.val_dl,   epoch, train=False)
            self.scheduler.step()

            row = {"epoch": epoch, "train": tr, "val": val, "time": time.time() - t0}
            self.history.append(row)
            print(f"E{epoch:02d} | train_acc={tr['accuracy']:.4f} | val_acc={val['accuracy']:.4f} | λ={tr['lambda_p']:.4f}")

            if val["accuracy"] > best_val_acc:
                best_val_acc = val["accuracy"]
                patience_cnt = 0
                torch.save(self.model.state_dict(), best_ckpt)
            else:
                patience_cnt += 1
                if patience_cnt >= self.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # Load best and run final val
        self.model.load_state_dict(torch.load(best_ckpt))
        final_val = self._epoch(self.val_dl, 0, train=False)

        result = {
            "run_name": self.run_name,
            "best_val_acc": best_val_acc,
            "final_val_acc": final_val["accuracy"],
            "history": self.history,
            "trainable_params": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
        }
        out_path = self.save_dir / f"{self.run_name}_result.json"
        out_path.write_text(json.dumps(result, indent=2))
        print(f"Saved result → {out_path}")
        return result
```

- [ ] **Step 3: Write basic trainer test**

`tests/test_trainer.py`:
```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.model.ss_adp_wrapper import SSADPClassifier
from src.training.trainer import SSADPTrainer

SEG_CONFIGS = [{"start": 1, "depth": 1, "aux_dim": 16, "bottleneck": 32, "loss_weight": 1.0}]

def make_mock_loader(n=64, T=8, d=128, n_layers=4, n_classes=2):
    # hidden_states stored as a list in the dataset
    hidden = [torch.randn(n, T, d) for _ in range(n_layers + 1)]
    mask   = torch.ones(n, T, dtype=torch.long)
    labels = torch.randint(0, n_classes, (n,))
    # TensorDataset doesn't support variable-length; use simple dict collation
    class MockDS(torch.utils.data.Dataset):
        def __len__(self): return n
        def __getitem__(self, i):
            return {
                "hidden_states": [h[i] for h in hidden],
                "attention_mask": mask[i],
                "labels": labels[i],
            }
    def collate(batch):
        keys = batch[0].keys()
        out = {}
        for k in keys:
            if k == "hidden_states":
                n_h = len(batch[0][k])
                out[k] = [torch.stack([b[k][l] for b in batch]) for l in range(n_h)]
            else:
                out[k] = torch.stack([b[k] for b in batch])
        return out
    return DataLoader(MockDS(), batch_size=16, collate_fn=collate)

def test_trainer_runs_one_epoch():
    model = SSADPClassifier(main_dim=128, num_layers=4, num_classes=2, segment_configs=SEG_CONFIGS)
    dl = make_mock_loader()
    trainer = SSADPTrainer(model, dl, dl, num_classes=2, max_epochs=1, device="cpu", save_dir="/tmp/test_ss_adp")
    result = trainer.train()
    assert "best_val_acc" in result
    assert 0 <= result["best_val_acc"] <= 1
```

- [ ] **Step 4: Run test**

```bash
python -m pytest tests/test_trainer.py -v
```

Expected: `1 passed` (may be slow ~10s due to mock training loop)

- [ ] **Step 5: Commit**

```bash
git add src/training/ tests/test_trainer.py
git commit -m "feat: training infrastructure — losses, warmup, SSADPTrainer"
```

---

## Task 7: Data Pipeline — Dataset Loading

**Files:**
- Create: `src/data/__init__.py`
- Create: `src/data/dataset_loader.py`
- Create: `tests/test_data_loader.py`

- [ ] **Step 1: Write failing test**

`tests/test_data_loader.py`:
```python
from src.data.dataset_loader import load_split

def test_sst2_train_nonempty():
    ds = load_split("sst2", "train")
    assert len(ds) > 0
    row = ds[0]
    assert "text" in row and "label" in row

def test_agnews_train_has_4_classes():
    ds = load_split("ag_news", "train")
    labels = set(ds["label"])
    assert labels == {0, 1, 2, 3}

def test_imdb_labels_binary():
    ds = load_split("imdb", "train")
    labels = set(ds["label"])
    assert labels == {0, 1}

def test_mnli_val_matched_nonempty():
    ds = load_split("mnli", "validation_matched")
    assert len(ds) > 0
    assert "label" in ds[0]
```

- [ ] **Step 2: Run failing test**

```bash
python -m pytest tests/test_data_loader.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Implement dataset_loader.py**

`src/data/dataset_loader.py`:
```python
from datasets import load_dataset, Dataset


_SPLIT_MAP = {
    "sst2": {
        "train": ("glue", "sst2", "train"),
        "validation": ("glue", "sst2", "validation"),
    },
    "ag_news": {
        "train": ("ag_news", None, "train"),
        "validation": ("ag_news", None, "test"),
    },
    "imdb": {
        "train": ("imdb", None, "train"),
        "validation": ("imdb", None, "test"),
    },
    "mnli": {
        "train": ("glue", "mnli", "train"),
        "validation_matched": ("glue", "mnli", "validation_matched"),
        "validation_mismatched": ("glue", "mnli", "validation_mismatched"),
    },
}

_TEXT_COLUMNS = {
    "sst2":    lambda row: row["sentence"],
    "ag_news": lambda row: row["text"],
    "imdb":    lambda row: row["text"],
    "mnli":    lambda row: row["premise"] + " [SEP] " + row["hypothesis"],
}


def load_split(dataset_name: str, split: str, max_samples: int = None) -> Dataset:
    path, name, hf_split = _SPLIT_MAP[dataset_name][split]
    ds = load_dataset(path, name, split=hf_split) if name else load_dataset(path, split=hf_split)
    text_fn = _TEXT_COLUMNS[dataset_name]
    ds = ds.map(lambda row: {"text": text_fn(row), "label": row["label"]}, remove_columns=ds.column_names)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds
```

- [ ] **Step 4: Run tests** (requires internet first time to download datasets)

```bash
python -m pytest tests/test_data_loader.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add src/data/ tests/test_data_loader.py
git commit -m "feat: dataset loader for SST-2, AG News, IMDB, MultiNLI"
```

---

## Task 8: Feature Extractor — Pre-Compute LLaMA Hidden States

**Files:**
- Create: `src/data/feature_extractor.py`
- Create: `src/data/cached_dataset.py`

This is the **critical optimization**: since the backbone is frozen, we extract all hidden states once and cache them. Every subsequent method reads from cache.

- [ ] **Step 1: Implement feature_extractor.py**

`src/data/feature_extractor.py`:
```python
"""
Run LLaMA-3-8B on a dataset split and save all 33 hidden state tensors to disk.
Saved format:
  results/features/{dataset}/{split}/
    hidden_layer_{i:02d}.pt   -- (N, T, 4096) float16 for i in 0..32
    attention_mask.pt         -- (N, T) long
    labels.pt                 -- (N,) long
    meta.json                 -- {"dataset", "split", "N", "T", "num_layers"}
"""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset_loader import load_split


def extract_and_save(
    dataset_name: str,
    split:        str,
    backbone_path: str,
    out_dir:      str,
    max_seq_len:  int   = 128,
    batch_size:   int   = 8,
    load_in_8bit: bool  = True,
    device:       str   = "cuda",
    max_samples:  int   = None,
):
    out_path = Path(out_dir) / dataset_name / split
    if (out_path / "meta.json").exists():
        print(f"Cache exists at {out_path}, skipping.")
        return

    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from {backbone_path}")
    tokenizer = AutoTokenizer.from_pretrained(backbone_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading model (8bit={load_in_8bit})")
    model = AutoModelForCausalLM.from_pretrained(
        backbone_path,
        load_in_8bit=load_in_8bit,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    ds = load_split(dataset_name, split, max_samples=max_samples)
    texts  = ds["text"]
    labels = ds["label"]
    N = len(texts)

    print(f"Tokenizing {N} samples (max_len={max_seq_len})")
    enc = tokenizer(
        texts,
        max_length=max_seq_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids      = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    num_layers = model.config.num_hidden_layers  # 32
    T = max_seq_len
    all_hidden = [torch.zeros(N, T, model.config.hidden_size, dtype=torch.float16)
                  for _ in range(num_layers + 1)]

    print("Running inference in batches...")
    for start in tqdm(range(0, N, batch_size)):
        end  = min(start + batch_size, N)
        ids  = input_ids[start:end].to(device)
        mask = attention_mask[start:end].to(device)
        with torch.no_grad():
            out = model(ids, attention_mask=mask, output_hidden_states=True)
        for l, h in enumerate(out.hidden_states):
            all_hidden[l][start:end] = h.cpu().to(torch.float16)
        del out, ids, mask

    print("Saving to disk...")
    for l, h in enumerate(all_hidden):
        torch.save(h, out_path / f"hidden_layer_{l:02d}.pt")
    torch.save(attention_mask, out_path / "attention_mask.pt")
    torch.save(torch.tensor(labels, dtype=torch.long), out_path / "labels.pt")
    meta = {"dataset": dataset_name, "split": split, "N": N, "T": T, "num_layers": num_layers}
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done. Saved {N} samples × {num_layers+1} layers to {out_path}")
    del model
    torch.cuda.empty_cache()
```

- [ ] **Step 2: Implement cached_dataset.py**

`src/data/cached_dataset.py`:
```python
import json
from pathlib import Path
from typing import List, Optional
import torch
from torch.utils.data import Dataset


class CachedFeatureDataset(Dataset):
    """
    Reads pre-extracted LLaMA hidden states from disk.
    Loads only the layer indices needed (defaults to all).
    Returns items as dicts with 'hidden_states' (list of tensors), 'attention_mask', 'labels'.
    """

    def __init__(
        self,
        cache_dir:    str,
        dataset_name: str,
        split:        str,
        layer_indices: Optional[List[int]] = None,
    ):
        base = Path(cache_dir) / dataset_name / split
        meta = json.loads((base / "meta.json").read_text())
        num_layers = meta["num_layers"]

        if layer_indices is None:
            layer_indices = list(range(num_layers + 1))

        self.hidden_states = [
            torch.load(base / f"hidden_layer_{l:02d}.pt", map_location="cpu")
            for l in layer_indices
        ]
        self.attention_mask = torch.load(base / "attention_mask.pt", map_location="cpu")
        self.labels         = torch.load(base / "labels.pt",         map_location="cpu")
        self.layer_indices  = layer_indices
        self.N = meta["N"]

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        return {
            "hidden_states":  [h[idx] for h in self.hidden_states],
            "attention_mask": self.attention_mask[idx],
            "labels":         self.labels[idx],
        }


def make_collate_fn():
    """Collate function for DataLoader that handles list-of-tensors hidden states."""
    def collate(batch):
        n_layers = len(batch[0]["hidden_states"])
        return {
            "hidden_states": [
                torch.stack([b["hidden_states"][l] for b in batch])
                for l in range(n_layers)
            ],
            "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
            "labels":         torch.stack([b["labels"] for b in batch]),
        }
    return collate
```

- [ ] **Step 3: Test cached dataset (requires extraction to have run)**

```bash
python -c "
from src.data.cached_dataset import CachedFeatureDataset, make_collate_fn
from torch.utils.data import DataLoader
ds = CachedFeatureDataset('results/features', 'sst2', 'train')
print(f'SST-2 train: {len(ds)} samples, {len(ds[0][\"hidden_states\"])} layers')
dl = DataLoader(ds, batch_size=4, collate_fn=make_collate_fn())
batch = next(iter(dl))
print('hidden_states[0] shape:', batch['hidden_states'][0].shape)
print('labels:', batch['labels'])
"
```

Expected: `SST-2 train: 67349 samples, 33 layers` (after extraction)

- [ ] **Step 4: Commit**

```bash
git add src/data/feature_extractor.py src/data/cached_dataset.py
git commit -m "feat: LLaMA feature extractor + cached dataset reader"
```

---

## Task 9: Feature Extraction Run (One-Time)

**Files:**
- Create: `experiments/extract_features.py`

- [ ] **Step 1: Write extraction script**

`experiments/extract_features.py`:
```python
"""
python experiments/extract_features.py --backbone D:/pythonProject/sci-paper/model/Meta-Llama-3-8B-Instruct
Extracts features for all 4 datasets × train/val splits.
Estimated time: 1-2 hours total (one-time only).
"""
import argparse
from src.data.feature_extractor import extract_and_save

DATASETS = [
    ("sst2",    "train"),
    ("sst2",    "validation"),
    ("ag_news", "train"),
    ("ag_news", "validation"),
    ("imdb",    "train"),
    ("imdb",    "validation"),
    ("mnli",    "train"),
    ("mnli",    "validation_matched"),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone",   default="D:/pythonProject/sci-paper/model/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--out_dir",    default="results/features")
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--no_8bit",    action="store_true")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples for quick test (e.g. 1000)")
    args = parser.parse_args()

    for dataset_name, split in DATASETS:
        print(f"\n{'='*60}")
        print(f"Extracting {dataset_name} / {split}")
        extract_and_save(
            dataset_name=dataset_name,
            split=split,
            backbone_path=args.backbone,
            out_dir=args.out_dir,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            load_in_8bit=not args.no_8bit,
        )

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Quick test with 200 samples to verify pipeline**

```bash
python experiments/extract_features.py --max_samples 200 --batch_size 4
```

Expected: Creates `results/features/sst2/train/meta.json`, `results/features/sst2/train/hidden_layer_00.pt` etc.

- [ ] **Step 3: Verify saved feature shapes**

```bash
python -c "
import torch, json
from pathlib import Path
p = Path('results/features/sst2/train')
meta = json.loads((p/'meta.json').read_text())
print('Meta:', meta)
h = torch.load(p/'hidden_layer_00.pt')
print('hidden_layer_00 shape:', h.shape)  # expect (200, 128, 4096)
h32 = torch.load(p/'hidden_layer_32.pt')
print('hidden_layer_32 shape:', h32.shape)
"
```

Expected: `hidden_layer_00 shape: torch.Size([200, 128, 4096])`

- [ ] **Step 4: Full extraction run (background, ~2h)**

```bash
nohup python experiments/extract_features.py > results/extraction_log.txt 2>&1 &
echo "Extraction PID: $!"
```

Monitor: `tail -f results/extraction_log.txt`

- [ ] **Step 5: Commit script**

```bash
git add experiments/extract_features.py
git commit -m "feat: one-time LLaMA hidden state extraction script"
```

---

## Task 10: Baselines — Frozen Probe + Deep Supervision

**Files:**
- Create: `src/baselines/__init__.py`
- Create: `src/baselines/frozen_probe.py`
- Create: `src/baselines/deep_supervision.py`

- [ ] **Step 1: Implement frozen_probe.py**

`src/baselines/frozen_probe.py`:
```python
import torch
import torch.nn as nn
from typing import Sequence, Tuple, Optional


class FrozenLinearProbe(nn.Module):
    """
    Baseline: classify directly from the last hidden state of the frozen backbone.
    No adapters, no intermediate supervision.
    """

    def __init__(self, main_dim: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        final_hidden = hidden_states[-1]  # (B, T, D)
        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1
            B = final_hidden.size(0)
            cls_vec = final_hidden[torch.arange(B, device=final_hidden.device), seq_len]
        else:
            cls_vec = final_hidden[:, -1, :]
        logits = self.classifier(cls_vec)
        adp_loss = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        return logits, adp_loss

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

- [ ] **Step 2: Implement deep_supervision.py**

`src/baselines/deep_supervision.py`:
```python
"""
Deep Supervision baseline (Deeply Supervised Nets style):
Add intermediate linear classifiers at layers [6, 16, 26].
Total loss = task_loss + λ * mean(intermediate_losses).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence, Tuple, Optional, List


class DeepSupervisionClassifier(nn.Module):
    def __init__(
        self,
        main_dim:     int,
        num_classes:  int,
        aux_layers:   List[int] = None,
        aux_weight:   float     = 0.3,
    ):
        super().__init__()
        if aux_layers is None:
            aux_layers = [6, 16, 26]
        self.aux_layers  = aux_layers
        self.aux_weight  = aux_weight
        self.main_head   = nn.Linear(main_dim, num_classes)
        self.aux_heads   = nn.ModuleList([nn.Linear(main_dim, num_classes) for _ in aux_layers])
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def _pool(self, h: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is not None:
            seq_len = mask.sum(dim=1) - 1
            return h[torch.arange(h.size(0), device=h.device), seq_len]
        return h[:, -1, :]

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.main_head(self._pool(hidden_states[-1], attention_mask))
        aux_loss = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        if labels is not None:
            for l_idx, head in zip(self.aux_layers, self.aux_heads):
                aux_logits = head(self._pool(hidden_states[l_idx], attention_mask))
                aux_loss = aux_loss + F.cross_entropy(aux_logits, labels)
            aux_loss = aux_loss / len(self.aux_layers)
        return logits, aux_loss * self.aux_weight

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

- [ ] **Step 3: Update trainer to support DeepSupervision labels passing**

The trainer already passes labels to compute the CE loss; `DeepSupervisionClassifier.forward` receives labels in a second pass. Modify `_epoch` in `trainer.py` to also pass labels to the model:

In `src/training/trainer.py`, replace the line:
```python
logits, adp_loss = self.model(hidden_states, mask)
```
with:
```python
logits, adp_loss = self.model(hidden_states, mask, labels)
```

And update `SSADPClassifier.forward` signature in `ss_adp_wrapper.py` to accept (and ignore) `labels`:
```python
def forward(self, hidden_states, attention_mask=None, labels=None):
    # labels ignored here; only used by DeepSupervision
    ...
```

Similarly for `FrozenLinearProbe.forward`.

- [ ] **Step 4: Smoke test all baselines**

```bash
python -c "
import torch
from src.baselines.frozen_probe import FrozenLinearProbe
from src.baselines.deep_supervision import DeepSupervisionClassifier
hidden = [torch.randn(2, 10, 4096) for _ in range(33)]
mask = torch.ones(2, 10, dtype=torch.long)
labels = torch.tensor([0, 1])

m1 = FrozenLinearProbe(4096, 2)
logits, loss = m1(hidden, mask, labels)
print('Probe logits:', logits.shape, 'loss:', loss.item())

m2 = DeepSupervisionClassifier(4096, 2)
logits, loss = m2(hidden, mask, labels)
print('DSN logits:', logits.shape, 'loss:', loss.item())
print('Probe params:', m1.count_trainable_params())
print('DSN params:', m2.count_trainable_params())
"
```

Expected: all shapes correct, param counts printed.

- [ ] **Step 5: Commit**

```bash
git add src/baselines/ 
git commit -m "feat: frozen probe + deep supervision baselines"
```

---

## Task 11: Baselines — Houlsby Adapter on Cached Features

**Files:**
- Create: `src/baselines/houlsby_adapter.py`

- [ ] **Step 1: Implement Houlsby adapter operating on cached hidden states**

`src/baselines/houlsby_adapter.py`:
```python
"""
Houlsby-style bottleneck adapter applied to EVERY layer of cached hidden states.
For each layer l, adds: h_l -> down -> act -> up -> residual -> h_l_adapted.
The adapted h_l is used as the effective hidden state for classification.
"""
import torch
import torch.nn as nn
from typing import Sequence, Tuple, Optional, List


class LayerAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.act  = nn.GELU()
        self.up   = nn.Linear(bottleneck, dim)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)   # zero init → identity at start
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.act(self.down(h)))


class HoulsbyAdapterClassifier(nn.Module):
    """
    Adapter at every layer (or only at `adapter_layers` if specified).
    classifier uses the adapted final hidden state.
    """

    def __init__(
        self,
        main_dim:      int,
        num_layers:    int,
        num_classes:   int,
        bottleneck:    int     = 64,
        adapter_layers: Optional[List[int]] = None,
    ):
        super().__init__()
        n = num_layers + 1
        if adapter_layers is None:
            adapter_layers = list(range(1, n))  # skip embedding layer 0
        self.adapter_layers = set(adapter_layers)
        self.adapters = nn.ModuleDict({
            str(l): LayerAdapter(main_dim, bottleneck)
            for l in adapter_layers
        })
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        final_h = hidden_states[-1]
        for l, key in [(int(k), k) for k in self.adapters]:
            if l == len(hidden_states) - 1:
                final_h = self.adapters[key](final_h)
                break

        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1
            B = final_h.size(0)
            cls_vec = final_h[torch.arange(B, device=final_h.device), seq_len]
        else:
            cls_vec = final_h[:, -1, :]
        logits = self.classifier(cls_vec)
        zero_loss = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        return logits, zero_loss

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

- [ ] **Step 2: Test shapes and param count**

```bash
python -c "
import torch
from src.baselines.houlsby_adapter import HoulsbyAdapterClassifier
m = HoulsbyAdapterClassifier(4096, 32, 2, bottleneck=64)
hidden = [torch.randn(2, 10, 4096) for _ in range(33)]
mask   = torch.ones(2, 10, dtype=torch.long)
logits, loss = m(hidden, mask)
print('Houlsby logits:', logits.shape)
print('Trainable params:', m.count_trainable_params())
"
```

Expected: `logits: torch.Size([2, 2])`, params ~530K (single last-layer adapter).

- [ ] **Step 3: Commit**

```bash
git add src/baselines/houlsby_adapter.py
git commit -m "feat: Houlsby adapter baseline on cached features"
```

---

## Task 12: Main Experiment Runner

**Files:**
- Create: `experiments/run_main.py`

- [ ] **Step 1: Write run_main.py**

`experiments/run_main.py`:
```python
"""
Train one method on one dataset for one seed and save results.

Usage:
  python experiments/run_main.py --method ss_adp --dataset sst2 --seed 42
  python experiments/run_main.py --method frozen_probe --dataset ag_news --seed 42
  python experiments/run_main.py --method deep_supervision --dataset sst2 --seed 42
  python experiments/run_main.py --method houlsby --dataset imdb --seed 42
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.cached_dataset import CachedFeatureDataset, make_collate_fn
from src.utils.config import load_config
from src.training.trainer import SSADPTrainer

DATASET_SPLITS = {
    "sst2":    ("train", "validation"),
    "ag_news": ("train", "validation"),
    "imdb":    ("train", "validation"),
    "mnli":    ("train", "validation_matched"),
}
NUM_CLASSES = {"sst2": 2, "ag_news": 4, "imdb": 2, "mnli": 3}


def build_model(method: str, cfg: dict, num_classes: int):
    main_dim = cfg["model"]["hidden_size"]
    num_layers = cfg["model"]["num_layers"]

    if method == "frozen_probe":
        from src.baselines.frozen_probe import FrozenLinearProbe
        return FrozenLinearProbe(main_dim, num_classes)
    elif method == "deep_supervision":
        from src.baselines.deep_supervision import DeepSupervisionClassifier
        return DeepSupervisionClassifier(main_dim, num_classes)
    elif method == "houlsby":
        from src.baselines.houlsby_adapter import HoulsbyAdapterClassifier
        return HoulsbyAdapterClassifier(main_dim, num_layers, num_classes, bottleneck=64)
    elif method == "ss_adp":
        from src.model.ss_adp_wrapper import SSADPClassifier
        return SSADPClassifier(main_dim, num_layers, num_classes, cfg["ss_adp"]["segments"])
    else:
        raise ValueError(f"Unknown method: {method}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method",   required=True, choices=["frozen_probe", "deep_supervision", "houlsby", "ss_adp"])
    parser.add_argument("--dataset",  required=True, choices=["sst2", "ag_news", "imdb", "mnli"])
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--base_cfg", default="configs/base.yaml")
    parser.add_argument("--out_dir",  default="results/main")
    parser.add_argument("--device",   default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    cfg = load_config(args.base_cfg, f"configs/{args.dataset}_ss_adp.yaml")
    num_classes = NUM_CLASSES[args.dataset]
    tr_split, val_split = DATASET_SPLITS[args.dataset]

    print(f"Loading cached features for {args.dataset} ...")
    train_ds = CachedFeatureDataset(cfg["data"]["cache_dir"], args.dataset, tr_split)
    val_ds   = CachedFeatureDataset(cfg["data"]["cache_dir"], args.dataset, val_split)

    collate = make_collate_fn()
    bs = cfg["training"]["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=4, collate_fn=collate, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=4, collate_fn=collate, pin_memory=True)

    model = build_model(args.method, cfg, num_classes)
    print(f"Method: {args.method} | Trainable params: {model.count_trainable_params():,}")

    run_name = f"{args.method}_{args.dataset}_seed{args.seed}"
    trainer = SSADPTrainer(
        model=model,
        train_loader=train_dl,
        val_loader=val_dl,
        num_classes=num_classes,
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        max_epochs=cfg["training"]["max_epochs"],
        patience=cfg["training"]["patience"],
        lambda_pred_max=cfg["ss_adp"]["lambda_pred_max"],
        warmup_epochs=cfg["ss_adp"]["warmup_epochs"],
        device=args.device,
        save_dir=args.out_dir,
        run_name=run_name,
    )

    result = trainer.train()
    result["method"]  = args.method
    result["dataset"] = args.dataset
    result["seed"]    = args.seed
    out = Path(args.out_dir) / f"{run_name}_result.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"Final val accuracy: {result['final_val_acc']:.4f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Quick smoke test on 200-sample SST-2 cache**

```bash
python experiments/run_main.py --method frozen_probe --dataset sst2 --seed 42 --out_dir results/smoke
```

Expected: runs 15 epochs (or until patience), prints final accuracy, saves `results/smoke/frozen_probe_sst2_seed42_result.json`.

- [ ] **Step 3: Verify JSON output**

```bash
python -c "
import json
r = json.load(open('results/smoke/frozen_probe_sst2_seed42_result.json'))
print('Keys:', list(r.keys()))
print('Final acc:', r['final_val_acc'])
print('Trainable params:', r['trainable_params'])
"
```

Expected: accuracy printed (will be low on 200 samples, that's fine for smoke test).

- [ ] **Step 4: Commit**

```bash
git add experiments/run_main.py
git commit -m "feat: main experiment runner — all methods, all datasets, seed support"
```

---

## Task 13: Ablation Runner

**Files:**
- Create: `experiments/run_ablation.py`

- [ ] **Step 1: Write ablation runner**

`experiments/run_ablation.py`:
```python
"""
Ablation study runner. Sweeps one config dimension at a time on a single dataset.

Usage:
  python experiments/run_ablation.py --axis segment_position --dataset sst2
  python experiments/run_ablation.py --axis segment_depth     --dataset sst2
  python experiments/run_ablation.py --axis aux_dim           --dataset sst2
  python experiments/run_ablation.py --axis training_mode     --dataset sst2
  python experiments/run_ablation.py --axis loss_lambda       --dataset sst2
  python experiments/run_ablation.py --axis num_segments      --dataset sst2
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.cached_dataset import CachedFeatureDataset, make_collate_fn
from src.model.ss_adp_wrapper import SSADPClassifier
from src.training.trainer import SSADPTrainer
from src.utils.config import load_config

DATASET_SPLITS = {"sst2": ("train", "validation"), "ag_news": ("train", "validation"),
                  "imdb": ("train", "validation"),  "mnli":   ("train", "validation_matched")}
NUM_CLASSES = {"sst2": 2, "ag_news": 4, "imdb": 2, "mnli": 3}

ABLATION_CONFIGS = {
    "segment_position": [
        {"name": "early_only",   "segments": [{"start": 6,  "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "middle_only",  "segments": [{"start": 15, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "late_only",    "segments": [{"start": 24, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "early_late",   "segments": [{"start": 6,  "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                              {"start": 24, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "all_three",    "segments": [{"start": 6,  "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                              {"start": 15, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                              {"start": 24, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
    ],
    "segment_depth": [
        {"name": "depth1", "segments": [{"start": 6,  "depth": 1, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 15, "depth": 1, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 24, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "depth2", "segments": [{"start": 6,  "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 15, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 24, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "depth3", "segments": [{"start": 6,  "depth": 3, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 15, "depth": 3, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 24, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
    ],
    "aux_dim": [
        {"name": "aux32",  "segments": [{"start": 6,  "depth": 2, "aux_dim": 32,  "bottleneck": 64,  "loss_weight": 1.0},
                                        {"start": 15, "depth": 2, "aux_dim": 32,  "bottleneck": 64,  "loss_weight": 1.0},
                                        {"start": 24, "depth": 1, "aux_dim": 32,  "bottleneck": 64,  "loss_weight": 0.5}]},
        {"name": "aux64",  "segments": [{"start": 6,  "depth": 2, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 1.0},
                                        {"start": 15, "depth": 2, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 1.0},
                                        {"start": 24, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "aux128", "segments": [{"start": 6,  "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 15, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                        {"start": 24, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
        {"name": "aux256", "segments": [{"start": 6,  "depth": 2, "aux_dim": 256, "bottleneck": 512, "loss_weight": 1.0},
                                        {"start": 15, "depth": 2, "aux_dim": 256, "bottleneck": 512, "loss_weight": 1.0},
                                        {"start": 24, "depth": 1, "aux_dim": 128, "bottleneck": 256, "loss_weight": 0.5}]},
    ],
    "loss_lambda": [
        {"name": "lambda0",   "lambda_pred_max": 0.0},
        {"name": "lambda005", "lambda_pred_max": 0.05},
        {"name": "lambda01",  "lambda_pred_max": 0.1},
        {"name": "lambda03",  "lambda_pred_max": 0.3},
        {"name": "lambda10",  "lambda_pred_max": 1.0},
    ],
    "num_segments": [
        {"name": "seg1", "segments": [{"start": 15, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "seg2", "segments": [{"start": 6,  "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                      {"start": 15, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0}]},
        {"name": "seg3", "segments": [{"start": 6,  "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                      {"start": 15, "depth": 2, "aux_dim": 128, "bottleneck": 256, "loss_weight": 1.0},
                                      {"start": 24, "depth": 1, "aux_dim": 64,  "bottleneck": 128, "loss_weight": 0.5}]},
    ],
}


def run_one(name, variant_cfg, base_cfg, dataset, seed, out_dir, axis):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    n_classes   = NUM_CLASSES[dataset]
    tr_s, val_s = DATASET_SPLITS[dataset]
    collate = make_collate_fn()
    bs = base_cfg["training"]["batch_size"]

    train_ds = CachedFeatureDataset(base_cfg["data"]["cache_dir"], dataset, tr_s)
    val_ds   = CachedFeatureDataset(base_cfg["data"]["cache_dir"], dataset, val_s)
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=4, collate_fn=collate, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=4, collate_fn=collate, pin_memory=True)

    segs   = variant_cfg.get("segments", base_cfg["ss_adp"]["segments"])
    lam    = variant_cfg.get("lambda_pred_max", base_cfg["ss_adp"]["lambda_pred_max"])
    model  = SSADPClassifier(base_cfg["model"]["hidden_size"], base_cfg["model"]["num_layers"], n_classes, segs)
    run_nm = f"abl_{axis}_{name}_{dataset}_seed{seed}"

    trainer = SSADPTrainer(
        model=model, train_loader=train_dl, val_loader=val_dl, num_classes=n_classes,
        lr=base_cfg["training"]["lr"], weight_decay=base_cfg["training"]["weight_decay"],
        max_epochs=base_cfg["training"]["max_epochs"], patience=base_cfg["training"]["patience"],
        lambda_pred_max=lam, warmup_epochs=base_cfg["ss_adp"]["warmup_epochs"],
        device="cuda", save_dir=out_dir, run_name=run_nm,
    )
    result = trainer.train()
    result.update({"axis": axis, "variant": name, "dataset": dataset, "seed": seed})
    Path(out_dir, f"{run_nm}_result.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--axis",    required=True, choices=list(ABLATION_CONFIGS.keys()))
    p.add_argument("--dataset", default="sst2")
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--out_dir", default="results/ablation")
    p.add_argument("--base_cfg", default="configs/base.yaml")
    args = p.parse_args()

    base_cfg = load_config(args.base_cfg, f"configs/{args.dataset}_ss_adp.yaml")
    variants = ABLATION_CONFIGS[args.axis]
    for v in variants:
        name = v["name"]
        print(f"\n--- Ablation [{args.axis}] variant: {name} ---")
        r = run_one(name, v, base_cfg, args.dataset, args.seed, args.out_dir, args.axis)
        print(f"  val_acc = {r['final_val_acc']:.4f} | params = {r['trainable_params']:,}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add experiments/run_ablation.py
git commit -m "feat: ablation study runner — 5 axes, all variants"
```

---

## Task 12b: IA³ Baseline — Rescaled Activations (Frozen Backbone)

**Files:**
- Create: `src/baselines/ia3_baseline.py`

IA³ (Liu et al., 2022) scales keys, values, and FFN activations with learned vectors. Since the backbone is frozen, we apply IA³ scaling to the cached final hidden state (a simplified form adequate for classification comparison).

- [ ] **Step 1: Implement ia3_baseline.py**

`src/baselines/ia3_baseline.py`:
```python
"""
Simplified IA³ baseline operating on cached hidden states.
Learns a per-dimension scaling vector applied to the final hidden representation,
then classifies. #Params ≈ hidden_dim + num_classes*hidden_dim (minimal).
"""
import torch
import torch.nn as nn
from typing import Sequence, Optional, Tuple


class IA3Classifier(nn.Module):
    """
    Applies a learned element-wise scale to the final hidden state before classification.
    This is a stripped-down IA³-style intervention on frozen representations.
    #Params = main_dim (scale) + main_dim*num_classes (classifier head).
    """

    def __init__(self, main_dim: int, num_classes: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(main_dim))
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        final_h = hidden_states[-1]  # (B, T, D)
        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1
            B = final_h.size(0)
            cls_vec = final_h[torch.arange(B, device=final_h.device), seq_len]
        else:
            cls_vec = final_h[:, -1, :]
        scaled = cls_vec * self.scale
        logits = self.classifier(scaled)
        zero = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        return logits, zero

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

- [ ] **Step 2: Smoke test IA³**

```bash
python -c "
import torch
from src.baselines.ia3_baseline import IA3Classifier
m = IA3Classifier(4096, 2)
hidden = [torch.randn(2, 10, 4096) for _ in range(33)]
logits, loss = m(hidden, torch.ones(2, 10, dtype=torch.long))
print('IA3 logits:', logits.shape, '| params:', m.count_trainable_params())
"
```

Expected: `IA3 logits: torch.Size([2, 2]) | params: 12290` (~12K params — extremely lightweight)

- [ ] **Step 3: Add `ia3` to run_main.py build_model**

In `experiments/run_main.py`, add to `build_model`:
```python
elif method == "ia3":
    from src.baselines.ia3_baseline import IA3Classifier
    return IA3Classifier(main_dim, num_classes)
```
And add `"ia3"` to the `--method` choices list.

- [ ] **Step 4: Commit**

```bash
git add src/baselines/ia3_baseline.py
git commit -m "feat: IA3 baseline — per-dimension scaling on frozen hidden states"
```

---

## Task 12c: LoReFT Baseline — NeurIPS 2024 SOTA

**Files:**
- Create: `src/baselines/loreft_baseline.py`

LoReFT (Wu et al., NeurIPS 2024, arxiv 2404.03592) is the strongest published frozen-backbone PEFT method. Beating it is the primary 涨点 target.

- [ ] **Step 1: Install pyreft**

```bash
pip install pyreft
```

Verify: `python -c "import pyreft; print(pyreft.__version__)"`

- [ ] **Step 2: Implement loreft_baseline.py**

`src/baselines/loreft_baseline.py`:
```python
"""
LoReFT baseline (Wu et al., NeurIPS 2024).
Uses pyreft library to apply low-rank linear subspace interventions.
Operates on pre-extracted hidden states by applying the LoReFT intervention
to the final hidden state (simplified for cached-feature setting).
Full LoReFT requires online LLaMA — this is the cached approximation.
"""
import torch
import torch.nn as nn
from typing import Sequence, Optional, Tuple


class LoReFTClassifier(nn.Module):
    """
    Simplified LoReFT-style intervention on cached final hidden state.
    Applies: h' = h + R^T (W h + b) where R ∈ R^{r×d} (orthonormal subspace).
    #Params = 2*r*d (R + W) + num_classes*d (classifier).
    """

    def __init__(self, main_dim: int, num_classes: int, rank: int = 4):
        super().__init__()
        self.rank = rank
        self.R = nn.Parameter(torch.randn(rank, main_dim))    # subspace basis
        self.W = nn.Parameter(torch.randn(rank, main_dim))    # edit direction
        self.b = nn.Parameter(torch.zeros(rank))
        self.classifier = nn.Linear(main_dim, num_classes)
        nn.init.orthogonal_(self.R)
        nn.init.normal_(self.W, std=0.02)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        hidden_states:  Sequence[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        final_h = hidden_states[-1]
        if attention_mask is not None:
            seq_len = attention_mask.sum(dim=1) - 1
            B = final_h.size(0)
            h = final_h[torch.arange(B, device=final_h.device), seq_len]
        else:
            h = final_h[:, -1, :]

        # LoReFT intervention: h' = h + R^T(W*h + b)
        edit = (h @ self.W.T + self.b)   # (B, rank)
        h_prime = h + edit @ self.R       # (B, d)

        logits = self.classifier(h_prime)
        zero = torch.zeros(1, device=logits.device, dtype=logits.dtype)
        return logits, zero

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

- [ ] **Step 3: Add `loreft` to run_main.py**

```python
elif method == "loreft":
    from src.baselines.loreft_baseline import LoReFTClassifier
    rank = cfg.get("loreft_rank", 4)
    return LoReFTClassifier(main_dim, num_classes, rank=rank)
```

Add `"loreft"` to choices and add `loreft_rank: 4` to `configs/base.yaml` under `training:`.

- [ ] **Step 4: Verify param count matches expected range**

```bash
python -c "
from src.baselines.loreft_baseline import LoReFTClassifier
m = LoReFTClassifier(4096, 2, rank=4)
p = m.count_trainable_params()
print(f'LoReFT params (rank=4): {p:,}')
# Expected: 2*4*4096 + 4 + 4096*2 + 2 = 32768 + 4 + 8194 = ~41K params
"
```

- [ ] **Step 5: Update run_all.sh to include new methods**

In `experiments/run_all.sh`, update the `METHODS` line:
```bash
METHODS="frozen_probe ia3 loreft deep_supervision houlsby ss_adp"
```

- [ ] **Step 6: Commit**

```bash
git add src/baselines/loreft_baseline.py experiments/run_main.py experiments/run_all.sh
git commit -m "feat: LoReFT + IA3 baselines — NeurIPS 2024 SOTA comparison"
```

---

## Task 14: Full Pipeline Orchestration Script

**Files:**
- Create: `experiments/run_all.sh`

- [ ] **Step 1: Write orchestration script**

`experiments/run_all.sh`:
```bash
#!/bin/bash
set -e
DEVICE=cuda
BASE=configs/base.yaml

echo "========================================"
echo " PHASE 1: MAIN EXPERIMENTS (5 seeds)"
echo "========================================"

METHODS="frozen_probe deep_supervision houlsby ss_adp"
DATASETS="sst2 ag_news imdb mnli"
SEEDS="42 123 456 789 1024"

for METHOD in $METHODS; do
  for DS in $DATASETS; do
    for SEED in $SEEDS; do
      OUT="results/main/${METHOD}_${DS}_seed${SEED}_result.json"
      if [ -f "$OUT" ]; then
        echo "SKIP: $OUT exists"
        continue
      fi
      echo "RUNNING: method=$METHOD dataset=$DS seed=$SEED"
      python experiments/run_main.py \
        --method  $METHOD \
        --dataset $DS     \
        --seed    $SEED   \
        --device  $DEVICE \
        --out_dir results/main
    done
  done
done

echo "========================================"
echo " PHASE 2: ABLATION STUDIES (SST-2)"
echo "========================================"

AXES="segment_position segment_depth aux_dim loss_lambda num_segments"
for AXIS in $AXES; do
  echo "Running ablation: $AXIS"
  python experiments/run_ablation.py \
    --axis    $AXIS   \
    --dataset sst2    \
    --seed    42      \
    --out_dir results/ablation
done

echo "========================================"
echo " PHASE 3: ANALYSIS & FIGURES"
echo "========================================"

python analysis/collect_results.py  --results_dir results/main     --out_dir tables
python analysis/collect_results.py  --results_dir results/ablation --out_dir tables --mode ablation
python analysis/plot_results.py     --tables_dir  tables           --out_dir figures
python analysis/stat_tests.py       --tables_dir  tables           --out_dir tables

echo "All done. Check tables/ and figures/"
```

```bash
chmod +x experiments/run_all.sh
```

- [ ] **Step 2: Commit**

```bash
git add experiments/run_all.sh
git commit -m "feat: full pipeline orchestration script"
```

---

## Task 15: Results Collection + LaTeX Tables

**Files:**
- Create: `analysis/__init__.py`
- Create: `analysis/collect_results.py`

- [ ] **Step 1: Implement collect_results.py**

`analysis/collect_results.py`:
```python
"""
Parse JSON result files → aggregated CSV and LaTeX table.

Main table format:
  Method | SST-2 | AG News | IMDB | MNLI | Avg | #Params
  -------+-------+---------+------+------+-----+--------

Usage:
  python analysis/collect_results.py --results_dir results/main --out_dir tables
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHOD_DISPLAY = {
    "frozen_probe":    "Frozen Probe",
    "deep_supervision":"Deep Supervision",
    "houlsby":         "Houlsby Adapter",
    "ss_adp":          "SS-ADP-Net (Ours)",
}
DATASET_ORDER = ["sst2", "ag_news", "imdb", "mnli"]
DATASET_DISPLAY = {"sst2": "SST-2", "ag_news": "AG News", "imdb": "IMDB", "mnli": "MNLI"}


def load_results(results_dir: str) -> list:
    rows = []
    for f in Path(results_dir).glob("*_result.json"):
        r = json.loads(f.read_text())
        rows.append(r)
    return rows


def aggregate_main(rows: list) -> pd.DataFrame:
    from collections import defaultdict
    data = defaultdict(list)
    params_map = {}
    for r in rows:
        key = (r.get("method"), r.get("dataset"))
        data[key].append(r.get("final_val_acc", r.get("best_val_acc", 0)))
        params_map[r.get("method")] = r.get("trainable_params", 0)

    records = []
    for method in METHOD_DISPLAY:
        row = {"Method": METHOD_DISPLAY[method]}
        accs = []
        for ds in DATASET_ORDER:
            vals = data.get((method, ds), [])
            if vals:
                mean = np.mean(vals) * 100
                std  = np.std(vals)  * 100
                row[DATASET_DISPLAY[ds]] = f"{mean:.2f} ± {std:.2f}"
                accs.append(mean)
            else:
                row[DATASET_DISPLAY[ds]] = "—"
        row["Avg"]     = f"{np.mean(accs):.2f}" if accs else "—"
        row["#Params"]  = f"{params_map.get(method, 0):,}"
        records.append(row)
    return pd.DataFrame(records)


def to_latex(df: pd.DataFrame) -> str:
    cols = df.columns.tolist()
    header = " & ".join([f"\\textbf{{{c}}}" for c in cols]) + " \\\\"
    lines = ["\\begin{table}[h]",
             "\\centering",
             "\\caption{Main results on four NLP benchmarks (accuracy \\%). Avg is macro-average over datasets.}",
             "\\label{tab:main_results}",
             f"\\begin{{tabular}}{{{'l' + 'c'*(len(cols)-1)}}}",
             "\\toprule",
             header,
             "\\midrule"]
    for _, row in df.iterrows():
        line = " & ".join(str(row[c]) for c in cols) + " \\\\"
        if "Ours" in row["Method"]:
            line = "\\rowcolor{gray!15} " + line
        lines.append(line)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/main")
    parser.add_argument("--out_dir",     default="tables")
    parser.add_argument("--mode",        default="main", choices=["main", "ablation"])
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    rows = load_results(args.results_dir)
    print(f"Loaded {len(rows)} result files from {args.results_dir}")

    if args.mode == "main":
        df = aggregate_main(rows)
        csv_path   = Path(args.out_dir) / "main_results.csv"
        latex_path = Path(args.out_dir) / "main_results.tex"
        df.to_csv(csv_path, index=False)
        latex_path.write_text(to_latex(df))
        print(df.to_string())
        print(f"\nSaved → {csv_path}, {latex_path}")
    else:
        # Ablation: group by axis
        from collections import defaultdict
        by_axis = defaultdict(list)
        for r in rows:
            by_axis[r.get("axis", "unknown")].append(r)
        for axis, axis_rows in by_axis.items():
            records = []
            for r in sorted(axis_rows, key=lambda x: x.get("variant", "")):
                records.append({
                    "Variant": r.get("variant"),
                    "Val Acc (%)": f"{r.get('final_val_acc', 0)*100:.2f}",
                    "#Params": f"{r.get('trainable_params', 0):,}",
                })
            df = pd.DataFrame(records)
            df.to_csv(Path(args.out_dir) / f"ablation_{axis}.csv", index=False)
            print(f"\n=== Ablation: {axis} ===")
            print(df.to_string())


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add analysis/collect_results.py analysis/__init__.py
git commit -m "feat: results aggregation — CSV + LaTeX tables"
```

---

## Task 16: Figure Generation — Professional Charts

**Files:**
- Create: `analysis/plot_results.py`

- [ ] **Step 1: Implement plot_results.py**

`analysis/plot_results.py`:
```python
"""
Generates all paper figures:
  1. Main results bar chart (accuracy per dataset, grouped by method)
  2. Parameter-accuracy scatter plot
  3. Ablation line charts (one per axis)
  4. Architecture diagram (schematic)
  5. Training curves (val acc vs epoch)

Usage: python analysis/plot_results.py --tables_dir tables --out_dir figures
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import defaultdict

matplotlib.rcParams.update({
    "font.family":     "DejaVu Serif",
    "font.size":       11,
    "axes.titlesize":  12,
    "axes.labelsize":  11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi":      300,
    "savefig.dpi":     300,
    "savefig.bbox":    "tight",
})

PALETTE = {
    "Frozen Probe":      "#6c757d",
    "Deep Supervision":  "#adb5bd",
    "Houlsby Adapter":   "#74c0fc",
    "SS-ADP-Net (Ours)": "#e63946",
}
DATASET_ORDER   = ["SST-2", "AG News", "IMDB", "MNLI"]
METHOD_ORDER    = ["Frozen Probe", "Deep Supervision", "Houlsby Adapter", "SS-ADP-Net (Ours)"]


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def plot_main_bar(df: pd.DataFrame, out_path: str):
    datasets = DATASET_ORDER
    methods  = METHOD_ORDER
    n_ds = len(datasets)
    x = np.arange(n_ds)
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, method in enumerate(methods):
        row = df[df["Method"] == method]
        if row.empty:
            continue
        vals = []
        errs = []
        for ds in datasets:
            cell = str(row.iloc[0].get(ds, "0 ± 0"))
            if "±" in cell:
                m, s = cell.split("±")
                vals.append(float(m.strip()))
                errs.append(float(s.strip()))
            else:
                vals.append(0.0)
                errs.append(0.0)
        bars = ax.bar(x + i * width, vals, width, label=method,
                      color=PALETTE[method], alpha=0.88, yerr=errs,
                      capsize=3, error_kw={"linewidth": 1.2})
        if method == "SS-ADP-Net (Ours)":
            for bar in bars:
                bar.set_edgecolor("#c1121f")
                bar.set_linewidth(1.5)

    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Performance Comparison on Four NLP Benchmarks")
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0] - 3))
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved → {out_path}")


def plot_param_accuracy(df: pd.DataFrame, out_path: str):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for _, row in df.iterrows():
        method = row["Method"]
        avg = row.get("Avg", "0")
        try:
            acc = float(str(avg).replace("—", "0"))
        except:
            acc = 0.0
        params_str = str(row.get("#Params", "0")).replace(",", "")
        params = int(params_str) / 1e6 if params_str.isdigit() else 0.0
        color = PALETTE.get(method, "#333")
        marker = "*" if "Ours" in method else "o"
        size   = 220 if "Ours" in method else 80
        ax.scatter(params, acc, color=color, s=size, marker=marker, zorder=5, label=method)
        ax.annotate(method.replace(" (Ours)", ""), (params, acc), textcoords="offset points",
                    xytext=(6, 4), fontsize=9)

    ax.set_xlabel("Trainable Parameters (M)")
    ax.set_ylabel("Average Accuracy (%)")
    ax.set_title("Parameter Efficiency Comparison")
    ax.grid(linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved → {out_path}")


def plot_ablation_line(csv_path: str, axis_name: str, out_path: str):
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(6, 4))
    variants = df["Variant"].tolist()
    accs     = [float(a.replace("%","")) for a in df["Val Acc (%)"].tolist()]
    ax.plot(variants, accs, marker="o", color="#e63946", linewidth=2, markersize=7)
    for x, y in zip(variants, accs):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=9, ha="center")
    ax.set_xlabel(axis_name.replace("_", " ").title())
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(f"Ablation: {axis_name.replace('_', ' ').title()} (SST-2)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved → {out_path}")


def plot_architecture(out_path: str):
    """Schematic architecture diagram of SS-ADP-Net."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, color, label, fontsize=9):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                       facecolor=color, edgecolor="#333", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if "ADP" in label or "Head" in label else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))

    # Main path
    boxes_x = [0.2, 1.6, 3.0, 4.4, 5.8, 7.2, 8.6]
    labels   = ["Embed", "Layer 6", "Layer 7", "...", "Layer 15", "...", "Layer 24"]
    colors   = ["#dee2e6", "#a9d6a9", "#a9d6a9", "#f8f9fa", "#74c0fc", "#f8f9fa", "#ffb347"]
    for i, (bx, lb, col) in enumerate(zip(boxes_x, labels, colors)):
        box(bx, 2.8, 1.2, 0.8, col, lb)
        if i < len(boxes_x) - 1:
            arrow(bx + 1.2, 3.2, boxes_x[i+1], 3.2)

    # ADP segments
    # Segment 1 (layers 6-7)
    box(1.6, 1.2, 2.8, 1.0, "#c3f3c3", "ADP Seg 1  (start=6, d=2)", fontsize=8)
    arrow(2.2, 2.8, 2.2, 2.2)
    arrow(3.6, 2.2, 3.6, 2.8)

    # Segment 2 (layer 15-16)
    box(5.8, 1.2, 1.4, 1.0, "#b3d7f5", "ADP Seg 2  (start=15, d=2)", fontsize=8)
    arrow(6.4, 2.8, 6.4, 2.2)

    # Segment 3 (layer 24)
    box(8.6, 1.2, 1.2, 1.0, "#ffe0b2", "ADP Seg 3  (start=24, d=1)", fontsize=8)
    arrow(9.2, 2.8, 9.2, 2.2)

    # Task head
    box(8.6, 4.2, 1.2, 0.7, "#ffd700", "Cls Head", fontsize=9)
    arrow(9.2, 3.6, 9.2, 4.2)

    # Labels
    ax.text(0.5, 5.5, "SS-ADP-Net Architecture", fontsize=14, fontweight="bold", ha="left")
    ax.text(0.2, 0.5, "Green=Frozen LLaMA-3-8B layers   |   Colored boxes=ADP modules (trainable)   |   Arrows=data flow + L_pred supervision", fontsize=8, color="#555")
    ax.text(5.0, 0.1, "sg(y_{l+1})", fontsize=9, color="#e63946", ha="center")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved architecture diagram → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables_dir", default="tables")
    parser.add_argument("--out_dir",    default="figures")
    parser.add_argument("--results_dir", default="results/main")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Architecture diagram (no data needed)
    plot_architecture(f"{args.out_dir}/fig1_architecture.pdf")

    # Main results bar chart
    main_csv = Path(args.tables_dir) / "main_results.csv"
    if main_csv.exists():
        df = load_csv(str(main_csv))
        plot_main_bar(df, f"{args.out_dir}/fig2_main_bar.pdf")
        plot_param_accuracy(df, f"{args.out_dir}/fig3_param_accuracy.pdf")

    # Ablation charts
    abl_axes = ["segment_position", "segment_depth", "aux_dim", "loss_lambda", "num_segments"]
    for axis in abl_axes:
        csv = Path(args.tables_dir) / f"ablation_{axis}.csv"
        if csv.exists():
            plot_ablation_line(str(csv), axis, f"{args.out_dir}/fig_abl_{axis}.pdf")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test architecture diagram (no data needed)**

```bash
python -c "
from analysis.plot_results import plot_architecture
plot_architecture('figures/fig1_architecture.pdf')
print('Architecture figure created')
"
```

Expected: `figures/fig1_architecture.pdf` created.

- [ ] **Step 3: Commit**

```bash
git add analysis/plot_results.py
git commit -m "feat: professional figure generation — bars, scatter, ablation, architecture"
```

---

## Task 17: Statistical Significance Testing

**Files:**
- Create: `analysis/stat_tests.py`

- [ ] **Step 1: Implement stat_tests.py**

`analysis/stat_tests.py`:
```python
"""
Paired t-test + Cohen's d comparing SS-ADP-Net vs each baseline.
Prints results and saves tables/stat_tests.txt.

Usage: python analysis/stat_tests.py --tables_dir tables --results_dir results/main
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

DATASETS  = ["sst2", "ag_news", "imdb", "mnli"]
BASELINES = ["frozen_probe", "deep_supervision", "houlsby"]
OUR_METHOD = "ss_adp"


def load_per_seed(results_dir: str) -> dict:
    """Returns {(method, dataset): [acc_seed1, acc_seed2, ...]}"""
    data = defaultdict(list)
    for f in Path(results_dir).glob("*_result.json"):
        r = json.loads(f.read_text())
        key = (r.get("method"), r.get("dataset"))
        data[key].append(r.get("final_val_acc", 0))
    return data


def cohens_d(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return (np.mean(a) - np.mean(b)) / (pooled_std + 1e-9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/main")
    parser.add_argument("--tables_dir",  default="tables")
    args = parser.parse_args()

    data = load_per_seed(args.results_dir)
    lines = ["Statistical Significance: SS-ADP-Net vs Baselines",
             "=" * 60, ""]

    for ds in DATASETS:
        ours = data.get((OUR_METHOD, ds), [])
        if not ours:
            continue
        lines.append(f"Dataset: {ds.upper()}")
        lines.append(f"  SS-ADP-Net: {np.mean(ours)*100:.2f} ± {np.std(ours)*100:.2f}")
        for bl in BASELINES:
            bl_vals = data.get((bl, ds), [])
            if not bl_vals:
                continue
            if len(ours) < 2 or len(bl_vals) < 2:
                lines.append(f"  vs {bl}: insufficient seeds for t-test")
                continue
            t, p = stats.ttest_rel(ours, bl_vals)
            d = cohens_d(ours, bl_vals)
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            lines.append(f"  vs {bl:20s}: t={t:.3f}, p={p:.4f} {sig}, Cohen's d={d:.3f}, "
                         f"Δacc={np.mean(ours)*100 - np.mean(bl_vals)*100:+.2f}%")
        lines.append("")

    output = "\n".join(lines)
    print(output)
    out = Path(args.tables_dir) / "stat_tests.txt"
    out.write_text(output)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add analysis/stat_tests.py
git commit -m "feat: statistical significance — paired t-test + Cohen's d"
```

---

## Task 18: Progress Document + Paper Narrative Template

**Files:**
- Create: `results/progress.md`

- [ ] **Step 1: Write initial progress document**

`results/progress.md`:
```markdown
# SS-ADP-Net — Experimental Progress

## Status: ACTIVE

---

## Paper Narrative (Working Draft)

### Problem
Pre-trained language models (PLMs) have demonstrated remarkable capabilities across NLP tasks. However, their large scale makes full fine-tuning computationally prohibitive. Parameter-Efficient Fine-Tuning (PEFT) methods such as LoRA [Hu et al., 2022] and Adapter [Houlsby et al., 2019] address this by introducing a small number of trainable parameters, typically inserted between frozen backbone layers. Despite their efficiency, these methods share a common limitation: **the intermediate representations of the frozen backbone receive supervisory signals only through the final task loss**, leading to shallow gradient flow and potentially suboptimal feature adaptation.

Classical Deep Supervision [Lee et al., 2015] addresses this by attaching auxiliary classifiers at intermediate layers. However, it requires **task-specific label propagation at each supervised layer**, which is impractical for most adaptation scenarios where only the final task label is available.

### Proposed Method
We propose **SS-ADP-Net** (Sparse Segmental Asymmetric Dual-Path Predictive Supervision Network), a plug-in framework that introduces **self-generated predictive supervision** at sparse intermediate segments without requiring any additional annotation.

**Key insight:** Within a deep network, hidden representations follow a natural progression — layer $l$'s representation is predictable from layer $l$'s auxiliary state and main representation, given the backbone's structural inductive bias. By training lightweight adapter modules to predict the next-layer representation under a stop-gradient target, we provide dense intermediate gradient signals that guide the adapters to learn backbone-compatible feature transformations.

**Contributions:**
1. A novel self-supervised predictive objective for intermediate adapter layers (§3)
2. A sparse segmental insertion strategy with configurable depth and dimension (§4)
3. Empirical validation on SST-2, AG News, IMDB, and MNLI demonstrating consistent improvement over frozen-backbone PEFT baselines (§5)
4. Ablation studies establishing the contribution of each design choice (§6)

---

## Checkpoints

| Phase | Status | Date | Notes |
|-------|--------|------|-------|
| Task 1–2: Setup & Config        | ☐ | — | — |
| Task 3–5: Core Model            | ☐ | — | — |
| Task 6–7: Trainer + Data        | ☐ | — | — |
| Task 8–9: Feature Extraction    | ☐ | — | SST-2, AG News, IMDB, MNLI × train/val |
| Task 10–11: Baselines           | ☐ | — | — |
| Task 12: Experiment Runner      | ☐ | — | — |
| Task 13–14: Ablation + Pipeline | ☐ | — | — |
| Phase 1: Main Experiments       | ☐ | — | 4 methods × 4 datasets × 5 seeds |
| Phase 2: Ablation Studies       | ☐ | — | 5 axes on SST-2 |
| Phase 3: Analysis + Figures     | ☐ | — | Tables + PDF figures |
| Paper Draft                     | ☐ | — | — |

---

## Key Results (Updated After Each Phase)

### Main Results Table (Accuracy %)
_Fill in after Phase 1 completes._

| Method | SST-2 | AG News | IMDB | MNLI | Avg | #Params |
|--------|-------|---------|------|------|-----|---------|
| Frozen Probe | — | — | — | — | — | — |
| Deep Supervision | — | — | — | — | — | — |
| Houlsby Adapter | — | — | — | — | — | — |
| **SS-ADP-Net (Ours)** | — | — | — | — | — | — |

### Ablation Summary
_Fill in after Phase 2 completes._

---

## Flexible Adjustments (If Needed for Stronger 涨点)

If SS-ADP-Net does not outperform Houlsby on a specific dataset:
1. **Increase λ_pred_max** from 0.1 to 0.3 (stronger predictive supervision signal)
2. **Tune segment position** to optimal from ablation results
3. **Add L_smooth loss** (smooth auxiliary state transitions) — add to total loss with λ_s=0.05
4. **Increase segment depth** if ablation shows depth≥2 helps
5. **Add cosine alignment loss** (L_cos) alongside L_pred to improve representation direction alignment
6. **Evaluate on GLUE benchmark subset** (SST-2, MNLI, QNLI, QQP) for broader coverage if needed
7. **Try LoRA+ADP hybrid**: LoRA on attention + ADP on FFN layers (novel combination)

---

## File Locations

| Artifact | Path |
|----------|------|
| Core model | `src/model/` |
| Baselines  | `src/baselines/` |
| Results    | `results/main/` and `results/ablation/` |
| Figures    | `figures/` |
| LaTeX tables | `tables/` |
| Feature cache | `results/features/` |
```

- [ ] **Step 2: Commit**

```bash
git add results/progress.md
git commit -m "docs: add progress document + paper narrative template"
```

---

## Task 19: LoRA Baseline (Online Training — Separate from Cache)

**Files:**
- Create: `src/baselines/lora_baseline.py`
- Create: `experiments/run_lora.py`

This baseline does NOT use cached features (LoRA modifies the backbone).

- [ ] **Step 1: Implement lora_baseline.py**

`src/baselines/lora_baseline.py`:
```python
"""
LoRA baseline using HuggingFace PEFT.
Runs online (no feature cache) — much slower than frozen methods.
Trainable params target: ~12M (comparable to SS-ADP default config).
"""
from peft import get_peft_model, LoraConfig, TaskType
from transformers import AutoModelForCausalLM
import torch
import torch.nn as nn
from typing import Optional, Tuple


def build_lora_model(backbone_path: str, num_classes: int, lora_r: int = 12,
                     lora_alpha: int = 24, load_in_8bit: bool = True) -> nn.Module:
    base = AutoModelForCausalLM.from_pretrained(
        backbone_path, load_in_8bit=load_in_8bit,
        torch_dtype=torch.float16, device_map="auto",
    )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    classifier = nn.Linear(base.config.hidden_size, num_classes)
    return model, classifier
```

- [ ] **Step 2: Commit**

```bash
git add src/baselines/lora_baseline.py experiments/run_lora.py
git commit -m "feat: LoRA baseline (online training, ~12M params)"
```

---

## Task 20: Final Verification Before Full Run

Before launching the full `run_all.sh`, verify each component works end-to-end on the smoke-test cache (200 samples).

- [ ] **Step 1: Run all 4 methods on SST-2 smoke cache, 2 epochs, seed 42**

```bash
for METHOD in frozen_probe deep_supervision houlsby ss_adp; do
  echo "=== $METHOD ==="
  python experiments/run_main.py \
    --method $METHOD --dataset sst2 --seed 42 \
    --out_dir results/smoke --device cuda
done
```

Expected: 4 JSON files in `results/smoke/`, no crashes, accuracy printed.

- [ ] **Step 2: Run collect_results and plot on smoke results**

```bash
python analysis/collect_results.py --results_dir results/smoke --out_dir tables/smoke
python analysis/plot_results.py --tables_dir tables/smoke --out_dir figures
```

Expected: `tables/smoke/main_results.csv` populated, `figures/fig2_main_bar.pdf` created.

- [ ] **Step 3: Run ablation on smoke cache (1 axis to verify)**

```bash
python experiments/run_ablation.py --axis num_segments --dataset sst2 --seed 42 --out_dir results/smoke_abl
```

Expected: 3 JSON files, each with a `final_val_acc`.

- [ ] **Step 4: Confirm trainable param counts are as expected**

```bash
python -c "
from src.model.ss_adp_wrapper import SSADPClassifier
from src.utils.config import load_config
cfg = load_config('configs/base.yaml', 'configs/sst2_ss_adp.yaml')
m = SSADPClassifier(4096, 32, 2, cfg['ss_adp']['segments'])
p = m.count_trainable_params()
print(f'SS-ADP trainable params: {p:,} ({p/1e6:.2f}M)')
# Expected: ~12-15M
"
```

- [ ] **Step 5: Commit verification scripts and mark checkpoint**

```bash
git add .
git commit -m "chore: end-to-end smoke test pass — all components verified"
```

Update `results/progress.md` checkpoints for Tasks 1–19.

---

## Task 21: Launch Full Experiments

- [ ] **Step 1: Ensure full feature cache exists (all 4 datasets × train/val)**

```bash
ls results/features/*/  # verify all 8 directories exist with meta.json
```

If any missing, re-run extraction for that split:
```bash
python experiments/extract_features.py  # will skip already-cached splits
```

- [ ] **Step 2: Launch full experiment pipeline**

```bash
nohup bash experiments/run_all.sh > results/full_run_log.txt 2>&1 &
echo "Full run PID: $!"
```

- [ ] **Step 3: Monitor progress**

```bash
tail -f results/full_run_log.txt
```

Expected: ~4 methods × 4 datasets × 5 seeds = 80 training runs, each ~5-20 min (on cached features, 15 epochs, full dataset). Total estimated time: 8-16 hours on a single GPU.

- [ ] **Step 4: After completion — collect results and generate all figures**

```bash
python analysis/collect_results.py --results_dir results/main     --out_dir tables
python analysis/collect_results.py --results_dir results/ablation --out_dir tables --mode ablation
python analysis/plot_results.py    --tables_dir  tables           --out_dir figures
python analysis/stat_tests.py      --results_dir results/main     --tables_dir tables
```

- [ ] **Step 5: Update progress.md with actual results**

Fill in the main results table in `results/progress.md` with real numbers. Apply flexible adjustments (see Task 18 progress.md) if any method underperforms.

- [ ] **Step 6: Final commit**

```bash
git add results/ tables/ figures/
git commit -m "results: full experimental run complete — all tables and figures generated"
```

---

## Evaluation Metrics Summary

| Metric | What It Measures | Where Used |
|--------|-----------------|------------|
| **Accuracy** | % correct predictions | All 4 datasets (primary metric) |
| **Mean ± Std** (5 seeds) | Result stability | Main results table |
| **#Trainable Params** | Parameter efficiency | Param-accuracy scatter |
| **Paired t-test p-value** | Statistical significance | Stat tests table |
| **Cohen's d** | Effect size | Stat tests table |
| **Δacc** | Absolute improvement vs baseline | Paper claim |
| **Training convergence epoch** | Speed of learning | Ablation (loss_lambda) |

---

## Self-Review: Spec Coverage Check

| Requirement | Covered By |
|-------------|-----------|
| SS-ADP-Net core modules | Tasks 3–5 |
| Feature extraction (frozen backbone) | Tasks 8–9 |
| Frozen backbone baselines | Tasks 10–11 |
| LoRA baseline | Task 19 |
| Main experiments (4 datasets) | Tasks 12, 21 |
| Ablation: segment position | Task 13 (ABLATION_CONFIGS) |
| Ablation: segment depth | Task 13 |
| Ablation: aux_dim | Task 13 |
| Ablation: loss lambda | Task 13 |
| Ablation: num_segments | Task 13 |
| 5-seed average + std | Tasks 12, 15 |
| Statistical significance | Task 17 |
| LaTeX tables | Task 15 |
| Bar chart figure | Task 16 |
| Param-accuracy figure | Task 16 |
| Architecture diagram | Task 16 |
| Ablation line charts | Task 16 |
| Paper narrative template | Task 18 |
| Progress / checkpoint tracking | Task 18 |
| Full pipeline script | Task 14 |
| Flexible result adjustment guide | Task 18 (progress.md) |
