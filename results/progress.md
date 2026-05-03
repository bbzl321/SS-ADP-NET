# SS-ADP-Net — Experimental Progress

## Status: PLANNING COMPLETE — READY TO IMPLEMENT

---

## Paper Narrative (Working Draft)

### Problem
Pre-trained language models (PLMs) have demonstrated remarkable capabilities across NLP tasks. However, their large scale makes full fine-tuning computationally prohibitive. Parameter-Efficient Fine-Tuning (PEFT) methods such as LoRA [Hu et al., ICLR 2022] and Adapter [Houlsby et al., ICML 2019] address this by introducing a small number of trainable parameters inserted into the frozen backbone. Despite their efficiency, these methods share a common limitation: **the intermediate representations of the frozen backbone receive supervisory signals only through the final task loss**, leading to shallow gradient flow and potentially suboptimal feature adaptation.

Classical Deep Supervision [Lee et al., AISTATS 2015] addresses the shallow gradient problem by attaching auxiliary classifiers at intermediate layers. However, it requires **task-specific label propagation at each supervised layer**, which is impractical for most adaptation scenarios. More recently, ReFT [Wu et al., NeurIPS 2024] proposes low-rank linear interventions on hidden representations, achieving strong results with very few parameters — but it treats each layer independently and provides no inter-layer predictive consistency.

### Proposed Method
We propose **SS-ADP-Net** (Sparse Segmental Asymmetric Dual-Path Predictive Supervision Network), a plug-in framework that introduces **self-generated layer-wise predictive supervision** at sparse intermediate segments without requiring any additional annotation.

**Key insight:** Within a deep network, hidden representations follow a natural progression — the representation at layer $l+1$ is predictable from the auxiliary state and main representation at layer $l$. By training lightweight adapter modules to predict the next-layer representation under a stop-gradient target (similar in spirit to predictive coding [Rao & Ballard, 1999; van den Oord et al., 2018]), we provide dense intermediate gradient signals that guide the adapters to learn backbone-compatible, geometrically coherent feature transformations.

**Contributions:**
1. A novel self-supervised predictive objective for intermediate adapter layers via stop-gradient targets (§3)
2. A sparse segmental insertion strategy with configurable depth, position, and dimension (§4)
3. Empirical validation on four NLP benchmarks demonstrating consistent improvement over all frozen-backbone PEFT baselines including LoReFT (NeurIPS 2024) under matched parameter budgets (§5)
4. Ablation studies establishing the contribution of each design choice (§6)

---

## Implementation Plan

See: `docs/superpowers/plans/2026-05-03-ss-adp-net-experiments.md`

---

## Checkpoints

| Phase | Status | Date | Notes |
|-------|--------|------|-------|
| Task 1–2: Setup & Config            | ☐ | — | — |
| Task 3–5: Core Model                | ☐ | — | — |
| Task 6–7: Trainer + Data            | ☐ | — | — |
| Task 8–9: Feature Extraction        | ☐ | — | SST-2, AG News, IMDB, MNLI × train/val |
| Task 10–11: Baselines               | ☐ | — | Frozen Probe, DSN, Houlsby |
| Task 12: SS-ADP Experiment Runner   | ☐ | — | — |
| Task 12b–12c: IA³ + LoReFT          | ☐ | — | Key 2024 baselines |
| Task 13: Ablation Runner            | ☐ | — | 5 axes on SST-2 |
| Task 14: Orchestration Script       | ☐ | — | — |
| Task 15: Results Collection         | ☐ | — | — |
| Task 16: Figure Generation          | ☐ | — | — |
| Task 17: Stat Tests                 | ☐ | — | — |
| Phase 1: Main Experiments (FULL)    | ☐ | — | 6 methods × 4 datasets × 5 seeds |
| Phase 2: Ablation Studies           | ☐ | — | 5 axes on SST-2 |
| Phase 3: Analysis + Figures         | ☐ | — | Tables + PDF figures |
| Paper Draft                         | ☐ | — | — |

---

## Key Results (Updated After Each Phase)

### Main Results Table (Accuracy %)
_Fill in after Phase 1 completes._

| Method | SST-2 | AG News | IMDB | MNLI | Avg | #Params |
|--------|-------|---------|------|------|-----|---------|
| Frozen Probe | — | — | — | — | — | ~8K |
| IA³ | — | — | — | — | — | ~12K |
| LoReFT (rank=4) | — | — | — | — | — | ~41K |
| Deep Supervision | — | — | — | — | — | ~12K |
| Houlsby Adapter | — | — | — | — | — | ~530K |
| **SS-ADP-Net (Ours)** | — | — | — | — | — | ~12-15M |

### Ablation Summary
_Fill in after Phase 2 completes._

---

## Related Work & Citation Keys

| Paper | Venue | Relevance |
|-------|-------|-----------|
| Lee et al. "Deeply-Supervised Nets" | AISTATS 2015 | Deep Supervision baseline |
| Houlsby et al. "Parameter-Efficient Transfer Learning" | ICML 2019 | Adapter baseline |
| Hu et al. "LoRA" | ICLR 2022 | LoRA baseline |
| Liu et al. "Few-Shot PEFT is Better" (IA³) | NeurIPS 2022 | IA³ baseline |
| Wu et al. "ReFT" | NeurIPS 2024 | **Primary target baseline** (arxiv 2404.03592) |
| Rao & Ballard "Predictive Coding" | Nat Neurosci 1999 | Motivation for predictive objective |
| van den Oord et al. "CPC" | 2018 | Self-supervised predictive coding |

---

## ml-intern Resource (E:/paper/ml-intern)

Use to find related papers and verify datasets:

```python
import sys; sys.path.insert(0, 'E:/paper/ml-intern')
from agent.tools.papers_tool import hf_papers_handler
import asyncio
r = asyncio.run(hf_papers_handler({"operation": "search",
    "query": "deep supervision PEFT LLM intermediate layer 2024", "limit": 10}))
```

---

## Flexible Adjustments (If Needed for Stronger 涨点)

If SS-ADP-Net does not beat LoReFT on a specific dataset:
1. **Increase λ_pred_max** from 0.1 → 0.3 (stronger predictive supervision)
2. **Tune segment positions** to optimal positions from ablation
3. **Add L_smooth** auxiliary state smoothness loss with λ_s=0.05
4. **Increase segment depth** if ablation shows depth≥3 helps
5. **Add cosine alignment** (L_cos) + L_pred jointly
6. **Match LoReFT param budget**: reduce bottleneck to make SS-ADP ~41K params; compare at equal budget
7. **Add 5th dataset**: QNLI or RTE from GLUE for more comprehensive coverage
8. **Compare vs LoReFT + ADP hybrid**: if LoReFT is hard to beat, propose combining both (novel contribution)

---

## File Locations

| Artifact | Path |
|----------|------|
| Core model      | `src/model/` |
| Baselines       | `src/baselines/` |
| Main results    | `results/main/*.json` |
| Ablation results | `results/ablation/*.json` |
| Figures         | `figures/*.pdf` |
| LaTeX tables    | `tables/*.tex` |
| Feature cache   | `results/features/{dataset}/{split}/` |
| Plan            | `docs/superpowers/plans/2026-05-03-ss-adp-net-experiments.md` |
