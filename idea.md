# Sparse Segmental Asymmetric Dual-Path Predictive Supervision Network

## 稀疏片段式非对称双路径预测监督网络，SS-ADP-Net

SS-ADP-Net 是一种可插拔的中间层预测监督框架。它在任意主干网络的若干指定层段中插入一个非对称辅助预测路径。该辅助路径不直接输出任务结果，而是通过内部辅助状态 y′y'**y**′ 预测主干网络下一层表示 yl+1y_{l+1}**y**l**+**1****，并使用主路径的 stop-gradient 表示作为自生成监督信号。该方法不需要隐藏状态标签，可以支持全量训练、冻结主干训练、稀疏片段插入、不同深度插入和多种辅助损失融合。

这个设计和已有的 deep supervision 有关联，因为 Deeply-Supervised Nets 的核心是在隐藏层加入 companion objectives；但你的方法不是让隐藏层直接接分类头，而是让辅助状态预测下一层主路径表示。 它也和 adapter/LoRA 这类参数高效微调思想相邻：adapter 模块强调在固定原网络参数的情况下插入少量可训练模块，LoRA 则冻结预训练权重并注入低秩可训练矩阵以减少训练参数量。

---

# 1. 主干网络定义

给定任意主干网络：

F=Fn−1∘Fn−2∘⋯∘F1\mathcal{F}=F_{n-1}\circ F_{n-2}\circ \cdots \circ F_1**F**=**F**n**−**1****∘**F**n**−**2****∘**⋯**∘**F**1****
输入样本为：

xx**x**
任务标签为：

tt**t**
主路径定义为：

y1=E(x)y_1=E(x)**y**1****=**E**(**x**)
yl+1=Fl(yl;θl),l=1,…,n−1y_{l+1}=F_l(y_l;\theta_l),\quad l=1,\dots,n-1**y**l**+**1****=**F**l****(**y**l****;**θ**l****)**,**l**=**1**,**…**,**n**−**1
最终输出：

t^=H(yn)\hat{t}=H(y_n)**t**^**=**H**(**y**n****)**
其中：

EE**E**
是输入嵌入层或初始特征提取器；

FlF_l**F**l
是第 ll**l** 个主干 block；

HH**H**
是任务头；

yly_l**y**l
是主路径第 ll**l** 层表示。

普通训练目标为：

Ltask=ℓ(t^,t)L_{\text{task}}=\ell(\hat{t},t)**L**task****=**ℓ**(**t**^**,**t**)**
分类任务中：

Ltask=CE⁡(t^,t)L_{\text{task}}=\operatorname{CE}(\hat{t},t)**L**task****=**CE**(**t**^**,**t**)**
回归任务中：

Ltask=∥t^−t∥22L_}=\|\hat-t\|_2^2**L**task=**∥**t**^**−**t**∥**2**2****
------------------------------------------------------------------------

# 2. 稀疏片段式 ADP 插入定义

SS-ADP-Net 不要求每一层都插入辅助路径，而是定义一组可配置片段：

B=j=1m\mathcal
==============

\{(s_j,d_j,r_j,b_j)\}_{j=1}^{m}**B**=**{(**s**j****,**d**j****,**r**j****,**b**j****)**}**j**=**1**m****
其中：

sjs_j**s**j
表示第 jj**j** 个 ADP 片段的起始层；

djd_j**d**j
表示该片段的插入深度，即连续运行多少个 ADP 步；

rjr_j**r**j
表示该片段的辅助状态维度；

bjb_j**b**j
表示该片段内部 bottleneck 维度；

mm**m**
表示一共插入多少个片段。

第 jj**j** 个片段覆盖的主干层集合为：

Sj=\mathcal_j
=============

\{s_j,s_j+1,\dots,s_j+d_j-1\}**S**j=**{**s**j****,**s**j+**1**,**…**,**s**j+**d**j−**1**}**
总插入层集合为：

S=⋃j=1mSj\mathcal
==================

\bigcup_{j=1}^{m}\mathcal{S}_j**S**=**j**=**1**⋃**m****S**j****
例如：

<pre class="overflow-visible! px-0!" data-start="1618" data-end="1754"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>segments = [</span><br/><span>    {start: 2, depth: 2, aux_dim: 64, bottleneck: 128},</span><br/><span>    {start: 5, depth: 1, aux_dim: 32, bottleneck: 64}</span><br/><span>]</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

表示：

第 2 层开始插入 2 个 ADP 步\text{第 2 层开始插入 2 个 ADP 步}**第** 2 **层开始插入** 2 **个** ADP **步**
第 5 层开始插入 1 个 ADP 步\text{第 5 层开始插入 1 个 ADP 步}**第** 5 **层开始插入** 1 **个** ADP **步**
结构示意：

<pre class="overflow-visible! px-0!" data-start="1836" data-end="2080"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>主路径:</span><br/><span>y1 ─► y2 ─► y3 ─► y4 ─► y5 ─► y6 ─► ... ─► yn</span><br/><span>      │      │              │</span><br/><span>      │      │              │</span><br/><span>     y'2 ─► y'3            y'5</span><br/><span>      │      │              │</span><br/><span>      ▼      ▼              ▼</span><br/><span>     y3p    y4p            y6p</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

这里的关键是：**辅助路径只在指定片段内部存在，不必贯穿整个网络。**

---

# 3. 单个 Segmental ADP-Adapter 模块

对于第 jj**j** 个片段，从起始层：

s=sjs=s_j**s**=**s**j****
开始，首先初始化辅助状态：

ys′=Ainit(j)(ys)y'_s=A^{(j)}_{\text{init}}(y_s)**y**s**′****=**A**init**(**j**)****(**y**s****)
然后对于片段内部第 kk**k** 个 ADP 步：

k=0,…,dj−1k=0,\dots,d_j-1**k**=**0**,**…**,**d**j****−**1**
对应主干层：

l=sj+kl=s_j+k**l**=**s**j****+**k**
构造拼接状态：

zl=[yl;yl′]z_l=[y_l;y'_l]**z**l=**[**y**l****;**y**l**′]
ADP-Adapter 输出两个量：

yl+1p=Pj,k(zl;ϕj,k)y^p_{l+1}=P_{j,k}(z_l;\phi_{j,k})**y**l**+**1**p=**P**j**,**k****(**z**l****;**ϕ**j**,**k****)**
yl+1′=Gj,k(zl;ψj,k)y'_{l+1}=G_{j,k}(z_l;\psi_{j,k})**y**l**+**1**′****=**G**j**,**k****(**z**l****;**ψ**j**,**k****)**
其中：

yl+1py^p_{l+1}**y**l**+**1**p**
是对主路径下一层表示的预测；

yl+1′y'_{l+1}**y**l**+**1**′**
是下一步辅助状态。

但是如果当前步是该片段最后一步：

k=dj−1k=d_j-1**k**=**d**j****−**1**
则可以只产生：

yl+1py^p_{l+1}**y**l**+**1**p**
而不产生：

yl+1′y'_{l+1}**y**l**+**1**′**
因为辅助片段到这里结束。

因此严格定义为：

yl+1p=Pj,k([yl;yl′]),k=0,…,dj−1y^p_=P_([y_l;y'_l]),\quad k=0,\dots,d_j-1**y**l**+**1**p****=**P**j**,**k****([**y**l****;**y**l**′****])**,**k**=**0**,**…**,**d**j****−**1
yl+1′=Gj,k([yl;yl′]),k=0,…,dj−2y'_=G_([y_l;y'_l]),\quad k=0,\dots,d_j-2**y**l**+**1**′****=**G**j**,**k****([**y**l****;**y**l**′****])**,**k**=**0**,**…**,**d**j****−**2
----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# 4. ADP 的自生成监督目标

SS-ADP-Net 不需要额外隐藏层标签。

普通数据集仍然是：

D={(x(q),t(q))}q=1N\mathcal{D}=\{(x^{(q)},t^{(q)})\}_{q=1}^{N}**D**=**{(**x**(**q**)**,**t**(**q**)**)**}**q**=**1**N****
不需要提供：

yltruey_l^{true}**y**l**t**r**u**e
也不需要提供：

yl′truey_l'^{true}**y**l**′**t**r**u**e
**对于每个插入层 ll**l**，主路径已经产生：

yl+1=Fl(yl)y_{l+1}=F_l(y_l)**y**l**+**1****=**F**l****(**y**l****)
于是 ADP 的内部目标定义为：

yl+1target=sg⁡(yl+1)y^_
========================

\operatorname{sg}(y_{l+1})**y**l**+**1**t**a**r**g**e**t****=**sg**(**y**l**+**1****)
其中：

sg⁡(⋅)\operatorname{sg}(\cdot)**sg**(**⋅**)
表示 stop-gradient。PyTorch 中对应 `detach()`，它会返回从当前计算图分离的新 Tensor，不再沿该目标反向传播梯度。

因此核心预测损失为：

Lpred(j,k)=∥ysj+k+1p−sg⁡(ysj+k+1)∥22L_}^
============================================

\left\|
y^p_
----

\operatorname{sg}(y_{s_j+k+1})
\right\|_2^2**L**pred**(**j**,**k**)=y**s**j+**k**+**1**p−**sg**(**y**s**j****+**k**+**1****)2**2****
也就是：

Lpred(j,k)=∥Pj,k([ysj+k;ysj+k′])−sg⁡(Fsj+k(ysj+k))∥22\boxed}^
==================================================================

\left\|
P_([y_;y'_])
------------

\operatorname(F_(y_))
\right\|_2^2
}**L**pred**(**j**,**k**)=P**j**,**k****([**y**s**j****+**k****;**y**s**j****+**k**′])**−**sg**(**F**s**j+**k****(**y**s**j****+**k****))2**2**
---------------------------------------------------------------------

# 5. 总体训练公式

## 5.1 片段式 ADP 预测损失

所有 ADP 片段的预测损失为：

LADP-pred=1Z∑j=1m∑k=0dj−1wj,k∥ysj+k+1p−sg⁡(ysj+k+1)∥22L_}
================================================================

\frac
\sum_^
\sum_^
w_
\left\|
y^p_
----

\operatorname{sg}(y_{s_j+k+1})
\right\|_2^2**L**ADP-pred=**Z**1j**=**1**∑**m****k**=**0**∑**d**j****−**1****w**j**,**k******y**s**j****+**k**+**1**p****−**sg**(**y**s**j****+**k**+**1****)****2**2**
其中：

wj,kw_{j,k}**w**j**,**k****
是每个 ADP 步的权重；

Z=∑j=1m∑k=0dj−1wj,kZ=\sum_{j=1}^{m}\sum_{k=0}^{d_j-1}w_{j,k}**Z**=**j**=**1**∑**m****k**=**0**∑**d**j****−**1****w**j**,**k****
用于归一化。

如果所有权重相同：

wj,k=1w_{j,k}=1**w**j**,**k****=**1**
则：

Z=∑j=1mdjZ=\sum_^d_j**Z**=**j**=**1**∑**m****d**j****
-------------------------------------------------------

## 5.2 主任务损失

Ltask=ℓ(H(yn),t)L_}
====================

\ell(H(y_n),t)**L**task=**ℓ**(**H**(**y**n)**,**t**)**
-------------------------------

## 5.3 最小稳定版总损失

最推荐第一版使用：

Ltotal=Ltask+λp(e)LADP-pred\boxed}
===================================

L_{\text{task}}
+
\lambda_p(e)L_{\text{ADP-pred}}
}**L**total=**L**task+**λ**p(**e**)**L**ADP-pred
其中：

λp(e)\lambda_p(e)**λ**p(**e**)
是带 warmup 的 ADP 权重。

---

# 6. 可融合损失函数池

SS-ADP-Net 的优势是可插拔，因此损失函数也可以模块化组合。

---

## 6.1 核心预测损失

Lpred=1Z∑j,kwj,k∥ysj+k+1p−sg⁡(ysj+k+1)∥22L_}
=================================================

\frac
\sum_
w_
\left\|
y^p_
----

\operatorname{sg}(y_{s_j+k+1})
\right\|_2^2**L**pred=**Z**1j**,**k**∑w**j**,**k**y**s**j+**k**+**1**p−**sg**(**y**s**j****+**k**+**1****)2**2****
作用：让辅助路径预测主路径下一层表示。

这是默认必须项。

---

## 6.2 非 detach 对齐损失

如果希望预测路径反过来轻微影响主路径，可以加入：

Lalign=1Z∑j,kwj,k∥ysj+k+1p−ysj+k+1∥22L_}
============================================

\frac
\sum_
w_
\left\|
y^p_
----

y_{s_j+k+1}
\right\|_2^2**L**align=**Z**1j**,**k**∑w**j**,**k**y**s**j+**k**+**1**p−**y**s**j****+**k**+**1**2**2**
但这会让梯度同时进入主路径和辅助路径，建议权重较小：

λa≪λp\lambda_a\ll \lambda_p**λ**a≪**λ**p
例如：

λa=0.01,λp=0.1\lambda_a=0.01,\quad \lambda_p=0.1**λ**a****=**0.01**,**λ**p****=**0.1**
------------------------------------------------------------------------------------------

## 6.3 辅助状态层内平滑损失

对于深度大于 1 的片段，可以约束辅助状态不要剧烈跳变：

Lsmooth=1Zs∑j=1m∑k=0dj−2∥ysj+k+1′−ysj+k′∥22L_}
======================================================

\frac
\sum_^
\sum_^
\left\|
y'_
---

y'_{s_j+k}
\right\|_2^2**L**smooth=**Z**s1j**=**1**∑**m****k**=**0**∑**d**j****−**2******y**s**j****+**k**+**1**′****−**y**s**j****+**k**′******2**2****
其中：

Zs=∑j=1m(dj−1)Z_s=\sum_{j=1}^{m}(d_j-1)**Z**s****=**j**=**1**∑**m****(**d**j****−**1**)**
该项只对：

dj≥2d_j\ge 2**d**j≥**2**
的片段有效。

---

## 6.4 辅助状态残差动力学损失

如果将辅助状态设计成残差更新：

yl+1′=yl′+Δyl′y'_{l+1}=y'_l+\Delta y'_l**y**l**+**1**′=**y**l**′****+**Δ**y**l**′****
其中：

Δyl′=Dj,k([yl;yl′])\Delta y'_l=D_{j,k}([y_l;y'_l])**Δ**y**l**′****=**D**j**,**k****([**y**l****;**y**l**′****])**
则可以加入：

Laux-dyn=1Zs∑j=1m∑k=0dj−2∥ysj+k+1′−(ysj+k′+Δysj+k′)∥22L_}
===================================================================

\frac
\sum_^
\sum_^
\left\|
y'_
---

\left(
y'_{s_j+k}
+
\Delta y'_{s_j+k}
\right)
\right\|_2^2**L**aux-dyn=**Z**s1j**=**1**∑**m****k**=**0**∑**d**j****−**2******y**s**j****+**k**+**1**′****−**(**y**s**j****+**k**′****+**Δ**y**s**j****+**k**′****)****2**2****
这个损失适合把 y′y'**y**′ 解释成一种可演化的辅助预测状态。

---

## 6.5 Cosine 表征方向损失

如果主表示是 embedding，MSE 可能过分惩罚尺度差异。可加入方向一致性：

Lcos=1Z∑j,kwj,k[1−cos⁡(ysj+k+1p,sg⁡(ysj+k+1))]L_}
=====================================================

\frac{1}{Z}
\sum_{j,k}
w_{j,k}
\left[
1-
\cos
\left(
y^p_{s_j+k+1},
\operatorname{sg}(y_{s_j+k+1})
\right)
\right]**L**cos=**Z**1j**,**k**∑w**j**,**k****[**1**−**cos**(**y**s**j****+**k**+**1**p,**sg**(**y**s**j****+**k**+**1****)**)**]**
其中：

cos⁡(a,b)=⟨a,b⟩∥a∥2∥b∥2\cos(a,b)
=======================================

\frac**cos**(**a**,**b**)**=**∥**a**∥**2****∥**b**∥**2****⟨**a**,**b**⟩
-------------------------------------

## 6.6 KL 分布匹配损失

如果 yl+1y_{l+1}**y**l**+**1**** 和 yl+1py^p_{l+1}**y**l**+**1**p** 可以解释为 logits，则可使用温度 KL：

LKL=1Z∑j,kwj,kDKL(softmax⁡(sg⁡(ysj+k+1)τ)∥softmax⁡(ysj+k+1pτ))L_}
========================================================================

\frac{1}{Z}
\sum_{j,k}
w_{j,k}
D_{\text{KL}}
\left(
\operatorname{softmax}
\left(
\frac{\operatorname{sg}(y_{s_j+k+1})}{\tau}
\right)
\middle\|
\operatorname{softmax}
\left(
\frac{y^p_{s_j+k+1}}{\tau}
\right)
\right)**L**KL=**Z**1j**,**k**∑w**j**,**k****D**KL(**softmax**(**τ**sg**(**y**s**j****+**k**+**1****))softmax**(**τ**y**s**j+**k**+**1**p**)**)**
其中：

τ\tau**τ**
是 temperature。

---

## 6.7 时序扩展损失

如果输入是序列：

x1:Tx_{1:T}**x**1**:**T****
主表示为：

yl,ty_{l,t}**y**l**,**t****
辅助状态为：

yl,t′y'_{l,t}**y**l**,**t**′**
预测为：

yl+1,tp=Pj,k([yl,t;yl,t′])y^p_{l+1,t}=P_{j,k}([y_{l,t};y'_{l,t}])**y**l**+**1**,**t**p=**P**j**,**k****([**y**l**,**t****;**y**l**,**t**′****])
则层间预测损失扩展为：

Lpred-time=1ZT∑j,k∑t=1Twj,k∥ysj+k+1,tp−sg⁡(ysj+k+1,t)∥22L_}
=================================================================

\frac
\sum_
\sum_^
w_
\left\|
y^p_
----

\operatorname{sg}(y_{s_j+k+1,t})
\right\|_2^2**L**pred-time=**ZT**1j**,**k**∑t**=**1**∑**T****w**j**,**k******y**s**j****+**k**+**1**,**t**p****−**sg**(**y**s**j****+**k**+**1**,**t****)****2**2****
定义辅助状态时间差分：

Δyl,t′=yl,t′−yl,t−1′\Delta y'_{l,t}=y'_{l,t}-y'_{l,t-1}**Δ**y**l**,**t**′=**y**l**,**t**′****−**y**l**,**t**−**1**′****
导数预测器：

Δy′^l,t=Dj,k([yl,t−1′;yl,t−1])\widehat_
============================================

D_{j,k}([y'_{l,t-1};y_{l,t-1}])**Δ**y**′l**,**t****=**D**j**,**k****([**y**l**,**t**−**1**′;**y**l**,**t**−**1****])
导数预测损失：

LΔy′=∑j,k∑t=2T∥Δy′^sj+k,t−sg⁡(ysj+k,t′−ysj+k,t−1′)∥22L_
=====================================================================

\sum_
\sum_^
\left\|
\widehat_
---------

\operatorname
\left(
y'_
---

y'_{s_j+k,t-1}
\right)
\right\|_2^2**L**Δ**y**′=**j**,**k**∑t**=**2**∑**T******Δ**y**′****s**j****+**k**,**t****−**sg**(**y**s**j****+**k**,**t**′****−**y**s**j****+**k**,**t**−**1**′****)****2**2****
时间一致性损失：

Ltemp-consist=∑j,k∑t=2T∥ysj+k,t′−(ysj+k,t−1′+Δy′^sj+k,t)∥22L_}
========================================================================

\sum_
\sum_^
\left\|
y'_
---

\left(
y'_{s_j+k,t-1}
+
\widehat{\Delta y'}_{s_j+k,t}
\right)
\right\|_2^2**L**temp-consist=**j**,**k**∑t**=**2**∑**T******y**s**j****+**k**,**t**′****−**(**y**s**j****+**k**,**t**−**1**′****+**Δ**y**′****s**j****+**k**,**t****)****2**2**
这个时序扩展可以与你自己的 DANN-LA 构想形成连续研究线：你的 DANN-LA 草稿中，导数分支使用并行 LSTM 显式学习有限差分导数，并用 value prediction、derivative prediction、self-consistency 三项损失约束动态一致性；SS-ADP 的时序扩展则是把这种“动态一致性”从外部观测 xtx_t**x**t**** 推广到内部辅助状态 yl,t′y'_{l,t}**y**l**,**t**′**。

---

## 6.8 完整融合损失

最完整的总目标可以写为：

Ltotal=Ltask+λp(e)Lpred+λa(e)Lalign+λs(e)Lsmooth+λr(e)Laux-dyn+λc(e)Lcos+λKL(e)LKL+λd(e)LΔy′+λt(e)Ltemp-consist\boxed}
================================================================================================================================

L_{\text{task}}
+
\lambda_p(e)L_{\text{pred}}
+
\lambda_a(e)L_{\text{align}}
+
\lambda_s(e)L_{\text{smooth}}
+
\lambda_r(e)L_{\text{aux-dyn}}
+
\lambda_c(e)L_{\text{cos}}
+
\lambda_{\text{KL}}(e)L_{\text{KL}}
+
\lambda_d(e)L_{\Delta y'}
+
\lambda_t(e)L_{\text{temp-consist}}
}**L**total=**L**task+**λ**p(**e**)**L**pred+**λ**a(**e**)**L**align+**λ**s(**e**)**L**smooth+**λ**r(**e**)**L**aux-dyn+**λ**c(**e**)**L**cos+**λ**KL(**e**)**L**KL+**λ**d(**e**)**L**Δ**y**′+**λ**t(**e**)**L**temp-consist
第一版最稳建议只用：

Ltotal=Ltask+λp(e)Lpred\boxed}
===============================

L_{\text{task}}
+
\lambda_p(e)L_{\text{pred}}
}**L**total=**L**task+**λ**p(**e**)**L**pred
第二版再加：

Ltotal=Ltask+λp(e)Lpred+λs(e)Lsmooth\boxed}
=============================================

L_{\text{task}}
+
\lambda_p(e)L_{\text{pred}}
+
\lambda_s(e)L_{\text{smooth}}
}**L**total=**L**task+**λ**p(**e**)**L**pred+**λ**s(**e**)**L**smooth
时序版再加：

Ltotal=Ltask+λp(e)Lpred-time+λd(e)LΔy′+λt(e)Ltemp-consist\boxed}
=====================================================================

L_}
+
\lambda_p(e)L_}
+
\lambda_d(e)L_
+
\lambda_t(e)L_}
}**L**total=**L**task+**λ**p(**e**)**L**pred-time+**λ**d(**e**)**L**Δ**y**′+**λ**t(**e**)**L**temp-consist
---------------------------------------------------------------

# 7. Loss 权重 warmup

ADP loss 不建议从训练初期就开满，因为早期主路径表示尚不稳定。

定义：

λq(e)=λqmax⁡⋅min⁡(1,eEwarmup)\lambda_q(e)
==============================================

\lambda_q^{\max}
\cdot
\min
\left(
1,\frac{e}{E_{\text{warmup}}}
\right)**λ**q(**e**)**=**λ**q**m**a**x⋅**min**(**1**,**E**warmupe)
其中：

q∈{p,a,s,r,c,KL,d,t}q\in\{p,a,s,r,c,\text{KL},d,t\}**q**∈**{**p**,**a**,**s**,**r**,**c**,**KL**,**d**,**t**}**
例如：

λp(e)=λpmax⁡⋅min⁡(1,eEwarmup)\lambda_p(e)
==============================================

\lambda_p^{\max}
\cdot
\min
\left(
1,\frac{e}{E_{\text{warmup}}}
\right)**λ**p(**e**)**=**λ**p**m**a**x⋅**min**(**1**,**E**warmupe)
最终：

Ltotal(e)=Ltask+λp(e)Lpred+λs(e)Lsmooth+⋯L_}(e)
==================================================

L_}
+
\lambda_p(e)L_}
+
\lambda_s(e)L_}
+\cdots**L**total(**e**)**=**L**task****+**λ**p(**e**)**L**pred+**λ**s(**e**)**L**smooth+**⋯
-------------------------------------------------------

# 8. 参数量控制

如果全层插入，每层都训练 GlG_l**G**l 和 PlP_l**P**l，参数量会变大。因此 SS-ADP-Net 通过三种方式控制参数。

## 8.1 片段数量控制

只插入：

mm**m**
个片段，而不是全层插入。

## 8.2 片段深度控制

每个片段只持续：

djd_j**d**j
个 ADP 步。

例如：

(2,2)(2,2)**(**2**,**2**)**
表示第 2 层开始插 2 个 ADP 步；

(5,1)(5,1)**(**5**,**1**)**
表示第 5 层只插 1 个 ADP 步。

## 8.3 Bottleneck 控制

令：

zl=[yl;yl′]∈Rdl+rjz_l=[y_l;y'_l]\in\mathbb{R}^{d_l+r_j}**z**l=**[**y**l****;**y**l**′]**∈**R**d**l+**r**j
先降维：

ul=Wdownzl,ul∈Rbju_l=W_{\text{down}}z_l,\quad u_l\in\mathbb{R}^{b_j}**u**l****=**W**down****z**l****,**u**l****∈**R**b**j****
再输出：

yl+1p=Wpreduly^p_{l+1}=W_{\text{pred}}u_l**y**l**+**1**p=**W**pred****u**l****
yl+1′=Wauxuly'_{l+1}=W_{\text{aux}}u_l**y**l**+**1**′****=**W**aux****u**l****
其中：

bj≪dlb_j\ll d_l**b**j≪**d**l
这使 ADP-Adapter 具有 parameter-efficient 特性。Adapter 模块的经典做法也使用 bottleneck 结构，以较少的任务特定参数扩展模型。

---

# 9. 训练模式

SS-ADP-Net 支持四种训练模式。

## 9.1 Frozen-Backbone SS-ADP

冻结主干网络：

θF  frozen\theta_F\;\text{frozen}**θ**Ffrozen
只训练：

θADP,θH\theta_{\text{ADP}},\theta_H**θ**ADP,**θ**H
目标：

min⁡θADP,θHLtask+λpLpred\min_{\theta_{\text{ADP}},\theta_H}
L_{\text{task}}
+
\lambda_pL_{\text{pred}}**θ**ADP,**θ**HminL**task****+**λ**pL**pred****
适合大模型或预训练模型。

---

## 9.2 Joint Sparse SS-ADP

主干和稀疏 ADP 片段一起训练：

θF,θADP,θH\theta_F,\theta_{\text{ADP}},\theta_H**θ**F,**θ**ADP,**θ**H
全部可训练，但：

∣S∣≪n|\mathcal{S}|\ll n**∣**S**∣**≪**n**
适合从零训练或中小模型。

---

## 9.3 Two-Stage SS-ADP

第一阶段训练主干：

min⁡θF,θHLtask\min_{\theta_F,\theta_H}L_{\text{task}}**θ**F,**θ**HminL**task**
第二阶段冻结主干，训练 ADP：

min⁡θADP,θHLtask+λpLpred\min_{\theta_{\text{ADP}},\theta_H}
L_{\text{task}}+\lambda_pL_{\text{pred}}**θ**ADP,**θ**HminL**task****+**λ**pL**pred****
第三阶段可选：只解冻最后几层主干微调：

min⁡θtop,θADP,θHLtask+λpLpred\min_},\theta_},\theta_H}
L_}+\lambda_pL_}**θ**top,**θ**ADP,**θ**HminL**task****+**λ**pL**pred****
----------------------------------------------------

## 9.4 Full SS-ADP Upper Bound

作为性能上限实验，可以在较多层插入较深片段并联合训练。

但它不是主推荐版本，而是 upper-bound baseline。

---

# 10. 核心算法

## Algorithm 1: Segmental ADP Forward

**Input:** 主干表示 {yl}l=1n\{y_l\}_{l=1}^{n}**{**y**l****}**l**=**1**n**，ADP 片段集合 B\mathcal{B}**B**

**Output:** ADP 辅助损失 LADPL_{\text{ADP}}**L**ADP

<pre class="overflow-visible! px-0!" data-start="9460" data-end="10216"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>1. L_ADP = 0</span><br/><span>2. Z = 0</span><br/><br/><span>3. for each segment j = 1,...,m do</span><br/><br/><span>4.     s = s_j</span><br/><span>5.     d = d_j</span><br/><br/><span>6.     Initialize auxiliary state:</span><br/><span>           y'_s = A_init^j(y_s)</span><br/><br/><span>7.     for k = 0,...,d-1 do</span><br/><br/><span>8.         l = s + k</span><br/><br/><span>9.         z_l = concat(y_l, y'_l)</span><br/><br/><span>10.        Predict next main representation:</span><br/><span>           y^p_{l+1} = P_{j,k}(z_l)</span><br/><br/><span>11.        Build self-generated target:</span><br/><span>           y^{target}_{l+1} = stop_gradient(y_{l+1})</span><br/><br/><span>12.        Compute prediction loss:</span><br/><span>           L_{j,k} = || y^p_{l+1} - y^{target}_{l+1} ||_2^2</span><br/><br/><span>13.        L_ADP = L_ADP + w_{j,k} L_{j,k}</span><br/><span>14.        Z = Z + w_{j,k}</span><br/><br/><span>15.        if k < d - 1 then</span><br/><span>16.            y'_{l+1} = G_{j,k}(z_l)</span><br/><span>17.        end if</span><br/><br/><span>18.    end for</span><br/><br/><span>19. end for</span><br/><br/><span>20. L_ADP = L_ADP / Z</span><br/><br/><span>21. return L_ADP</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

---

## Algorithm 2: SS-ADP-Net Forward with Backbone

**Input:** 样本 xx**x**，主干网络 F\mathcal{F}**F**，片段集合 B\mathcal{B}**B**

**Output:** 任务输出 t^\hat{t}**t**^，ADP 损失 LADPL_{\text{ADP}}**L**ADP

<pre class="overflow-visible! px-0!" data-start="10393" data-end="10575"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>1. y_1 = E(x)</span><br/><br/><span>2. for l = 1,...,n-1 do</span><br/><span>3.     y_{l+1} = F_l(y_l)</span><br/><span>4. end for</span><br/><br/><span>5. L_ADP = SegmentalADPForward({y_l}_{l=1}^{n}, B)</span><br/><br/><span>6. t_hat = H(y_n)</span><br/><br/><span>7. return t_hat, L_ADP</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

注意：这里可以先完整计算主路径，再计算 ADP 片段。这种实现更干净，因为 ADP 只依赖已经得到的：

yl,yl+1y_l,y_**y**l,**y**l**+**1****
------------------------

## Algorithm 3: SS-ADP-Net Training

**Input:** 数据集 D\mathcal{D}**D**，模型参数 Θ\Theta**Θ**，片段集合 B\mathcal{B}**B**，优化器

**Output:** 训练后的模型

<pre class="overflow-visible! px-0!" data-start="10785" data-end="11406"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>1. Initialize backbone, task head, and ADP segment parameters.</span><br/><br/><span>2. Choose training mode:</span><br/><span>       frozen backbone / joint sparse / two-stage / full upper bound</span><br/><br/><span>3. for epoch e = 1,...,E do</span><br/><br/><span>4.     λ_p = warmup(e, λ_p_max)</span><br/><br/><span>5.     for each mini-batch (x,t) do</span><br/><br/><span>6.         Forward:</span><br/><span>              t_hat, L_ADP = SS_ADP_Net(x)</span><br/><br/><span>7.         Task loss:</span><br/><span>              L_task = loss(t_hat, t)</span><br/><br/><span>8.         Total loss:</span><br/><span>              L_total = L_task + λ_p L_ADP</span><br/><br/><span>9.         Backpropagation:</span><br/><span>              compute ∇Θ L_total</span><br/><br/><span>10.        Optimizer step:</span><br/><span>              update trainable parameters</span><br/><br/><span>11.    end for</span><br/><br/><span>12. end for</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

---

# 11. 模块插件接口

SS-ADP-Net 最好实现成四个组件。

<pre class="overflow-visible! px-0!" data-start="11450" data-end="11518"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>SSADPAdapter</span><br/><span>SSADPSegment</span><br/><span>SSADPWrappedModel</span><br/><span>SSADPTrainer</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

---

## 11.1 SSADPAdapter

单步 ADP 模块：

(yl,yl′,yl+1)↦(yl+1p,yl+1′,Lj,k)(y_l,y'_l,y_{l+1})\mapsto
(y^p_{l+1},y'_{l+1},L_{j,k})**(**y**l****,**y**l**′,**y**l**+**1****)**↦**(**y**l**+**1**p,**y**l**+**1**′,**L**j**,**k****)
接口：

<pre class="overflow-visible! px-0!" data-start="11626" data-end="11734"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">y_pred_next</span><span>, </span><span class="ͼm">y_aux_next</span><span>, </span><span class="ͼm">loss</span><span></span><span class="ͼg">=</span><span></span><span class="ͼm">adapter</span><span>(</span><br/><span></span><span class="ͼm">y_l</span><span class="ͼg">=</span><span class="ͼm">y_l</span><span>,</span><br/><span></span><span class="ͼm">y_aux_l</span><span class="ͼg">=</span><span class="ͼm">y_aux_l</span><span>,</span><br/><span></span><span class="ͼm">y_next</span><span class="ͼg">=</span><span class="ͼm">y_next</span><br/><span>)</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

---

## 11.2 SSADPSegment

一个连续片段：

(sj,dj,rj,bj)(s_j,d_j,r_j,b_j)**(**s**j****,**d**j,**r**j,**b**j)**
内部包含：

Ainit(j)A_}^**A**init**(**j**)
**k=0dj−1\{P_\}_^****k**=**0**d**j****−**1**
k=0dj−2\{G_\}_^****k**=**0**d**j****−**2**
--------------------------------------------

## 11.3 SSADPWrappedModel

包装主干网络：

<pre class="overflow-visible! px-0!" data-start="11940" data-end="12030"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">outputs</span><span></span><span class="ͼg">=</span><span></span><span class="ͼm">model</span><span>(</span><span class="ͼm">x</span><span>)</span><br/><span class="ͼm">logits</span><span></span><span class="ͼg">=</span><span></span><span class="ͼm">outputs</span><span>[</span><span class="ͼk">"logits"</span><span>]</span><br/><span class="ͼm">adp_loss</span><span></span><span class="ͼg">=</span><span></span><span class="ͼm">outputs</span><span>[</span><span class="ͼk">"adp_loss"</span><span>]</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

---

## 11.4 SSADPTrainer

负责：

Ltask+λLADPL_{\text{task}}+\lambda L_{\text{ADP}}**L**task+**λ**L**ADP**
的组合、warmup、冻结主干、梯度裁剪、日志记录。

---

# 12. 插件化配置格式

推荐配置：

<pre class="overflow-visible! px-0!" data-start="12165" data-end="12687"><div class="relative w-full mt-4 mb-1"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">ss_adp_config</span><span></span><span class="ͼg">=</span><span> {</span><br/><span></span><span class="ͼk">"mode"</span><span>: </span><span class="ͼk">"joint_sparse"</span><span>,  </span><span class="ͼe"># frozen, joint_sparse, two_stage, full_upper</span><br/><span></span><span class="ͼk">"lambda_pred"</span><span>: </span><span class="ͼj">0.1</span><span>,</span><br/><span></span><span class="ͼk">"warmup_epochs"</span><span>: </span><span class="ͼj">20</span><span>,</span><br/><span></span><span class="ͼk">"detach_target"</span><span>: </span><span class="ͼj">True</span><span>,</span><br/><span></span><span class="ͼk">"segments"</span><span>: [</span><br/><span>        {</span><br/><span></span><span class="ͼk">"start"</span><span>: </span><span class="ͼj">2</span><span>,</span><br/><span></span><span class="ͼk">"depth"</span><span>: </span><span class="ͼj">2</span><span>,</span><br/><span></span><span class="ͼk">"aux_dim"</span><span>: </span><span class="ͼj">64</span><span>,</span><br/><span></span><span class="ͼk">"bottleneck"</span><span>: </span><span class="ͼj">128</span><span>,</span><br/><span></span><span class="ͼk">"loss_weight"</span><span>: </span><span class="ͼj">1.0</span><br/><span>        },</span><br/><span>        {</span><br/><span></span><span class="ͼk">"start"</span><span>: </span><span class="ͼj">5</span><span>,</span><br/><span></span><span class="ͼk">"depth"</span><span>: </span><span class="ͼj">1</span><span>,</span><br/><span></span><span class="ͼk">"aux_dim"</span><span>: </span><span class="ͼj">32</span><span>,</span><br/><span></span><span class="ͼk">"bottleneck"</span><span>: </span><span class="ͼj">64</span><span>,</span><br/><span></span><span class="ͼk">"loss_weight"</span><span>: </span><span class="ͼj">0.5</span><br/><span>        }</span><br/><span>    ]</span><br/><span>}</span></code></pre></div></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>

数学上：

B=j=1m\mathcal
==============

\{(s_j,d_j,r_j,b_j,w_j)\}_^**B**=****j**=**1**m****
-------------------------------------------

# 13. 架构适配方式

## 13.1 MLP

yl∈RB×dly_l\in\mathbb{R}^{B\times d_l}**y**l∈**R**B**×**d**l**
拼接：

zl=[yl;yl′]∈RB×(dl+rj)z_l=[y_l;y'_l]\in\mathbb{R}^{B\times(d_l+r_j)}**z**l=**[**y**l****;**y**l**′]**∈**R**B**×**(**d**l****+**r**j)**
使用 MLP 实现：

Pj,k,Gj,kP_,G_**P**j**,**k****,**G**j**,**k****
-------------------------------

## 13.2 CNN

yl∈RB×Cl×Hl×Wly_l\in\mathbb{R}^{B\times C_l\times H_l\times W_l}**y**l∈**R**B**×**C**l×**H**l×**W**l
**yl′∈RB×Rj×Hl×Wly'_l\in\mathbb{R}^{B\times R_j\times H_l\times W_l}**y**l**′∈**R**B**×**R**j×**H**l×**W**l
沿 channel 维拼接：

zl=Concat⁡C(yl,yl′)z_l=\operatorname{Concat}_{C}(y_l,y'_l)**z**l****=**Concat**C****(**y**l****,**y**l**′****)**
使用 1×11\times1**1**×**1** 或 3×33\times3**3**×**3** 卷积实现：

Pj,k,Gj,kP_{j,k},G_{j,k}**P**j**,**k****,**G**j**,**k****
如果 yl+1y_{l+1}**y**l**+**1**** 尺寸变化，需要 projection：

Πj,k:zl↦shape(yl+1)\Pi_: z_l\mapsto \text(y_)**Π**j**,**k****:**z**l↦**shape**(**y**l**+**1****)
----------------------------------------------------------------------------

## 13.3 Transformer

yl∈RB×T×dy_l\in\mathbb{R}^{B\times T\times d}**y**l∈**R**B**×**T**×**d
yl′∈RB×T×ry'_l\in\mathbb{R}^{B\times T\times r}**y**l**′∈**R**B**×**T**×**r**
拼接：

zl∈RB×T×(d+r)z_l\in\mathbb{R}^{B\times T\times(d+r)}**z**l∈**R**B**×**T**×**(**d**+**r**)
使用 token-wise MLP 或轻量 attention 实现：

Pj,k,Gj,kP_,G_**P**j**,**k****,**G**j**,**k****
-------------------------------

# 14. 方法创新点总结

SS-ADP-Net 的完整定义可以概括为：

SS-ADP-Net=Backbone+Sparse Segmental ADP-Adapters+Self-generated Predictive Supervision\boxed
=============================================================================================

\text{Backbone}
+
\text{Sparse Segmental ADP-Adapters}
+
\text{Self-generated Predictive Supervision}
}**SS-ADP-Net**=**Backbone**+**Sparse Segmental ADP-Adapters**+**Self-generated Predictive Supervision**
它的核心特征：

1. **非对称双路径** ：主路径完整从输入到输出，辅助路径只存在于指定中间片段。
2. **片段式插入** ：通过 (sj,dj)(s_j,d_j)**(**s**j****,**d**j)** 控制插入位置和深度。
3. **参数可控** ：通过 rj,bjr_j,b_j**r**j,**b**j 控制辅助状态维度和 bottleneck 维度。
4. **无需隐藏标签** ：目标来自 sg⁡(yl+1)\operatorname{sg}(y_{l+1})**sg**(**y**l**+**1****)。
5. **可冻结主干** ：支持 adapter-style 参数高效训练。
6. **可融合多种 loss** ：支持预测、对齐、平滑、残差动力学、cosine、KL、时序一致性等损失。

---

# 15. 论文式定义段落

可以直接写进论文：

**We propose Sparse Segmental Asymmetric Dual-Path Predictive Supervision Network, a plug-in framework for introducing self-generated layer-wise predictive supervision into arbitrary backbone networks. Given a backbone representation yly_l**y**l****, SS-ADP-Net inserts auxiliary predictive paths only over a sparse set of layer segments B={(sj,dj,rj,bj)}j=1m\mathcal{B}=\{(s_j,d_j,r_j,b_j)\}_{j=1}^{m}**B**=**{(**s**j****,**d**j****,**r**j****,**b**j****)**}**j**=**1**m****. Within each segment, an auxiliary state yl′y'_l**y**l**′** is initialized from the local backbone representation and propagated for djd_j**d**j**** ADP steps. At each step, the auxiliary state and the current main representation jointly predict the next-layer main representation yl+1py^p_{l+1}**y**l**+**1**p**, supervised by the stop-gradient target sg⁡(yl+1)\operatorname{sg}(y_{l+1})**sg**(**y**l**+**1****). This yields a self-supervised intermediate objective without requiring hidden-state annotations. By controlling segment location, segment depth, auxiliary dimension, and bottleneck size, SS-ADP-Net provides a parameter-efficient alternative to full auxiliary-path training and supports both frozen-backbone and joint sparse training.**

中文：

**我们提出稀疏片段式非对称双路径预测监督网络 SS-ADP-Net，这是一种可插拔框架，可向任意主干网络引入自生成的层级预测监督。给定主干表示 yly_l**y**l****，SS-ADP-Net 只在一组稀疏层段 B={(sj,dj,rj,bj)}j=1m\mathcal{B}=\{(s_j,d_j,r_j,b_j)\}_{j=1}^{m}**B**=**{(**s**j****,**d**j****,**r**j****,**b**j****)**}**j**=**1**m**** 中插入辅助预测路径。在每个片段内，辅助状态 yl′y'_l**y**l**′** 由局部主干表示初始化，并在该片段中传播 djd_j**d**j**** 个 ADP 步。每一步中，辅助状态与当前主路径表示共同预测下一层主路径表示 yl+1py^p_{l+1}**y**l**+**1**p**，并由 stop-gradient 目标 sg⁡(yl+1)\operatorname{sg}(y_{l+1})**sg**(**y**l**+**1****) 监督。该机制不需要隐藏状态标注。通过控制片段位置、片段深度、辅助维度和瓶颈维度，SS-ADP-Net 在全量辅助路径训练之外提供了一种参数高效的替代方案，并同时支持冻结主干训练和稀疏联合训练。**

---

# 16. 最终最小可跑版本

第一版实验建议只采用：

B=\mathcal
==========

\{(2,2,64,128),(5,1,32,64)\}**B**=
Ltotal=Ltask+λp(e)LpredL_}
===========================

L_{\text{task}}
+
\lambda_p(e)
L_{\text{pred}}**L**total=**L**task+**λ**p(**e**)**L**pred
其中：

Lpred=1Z∑j,kwj,k∥Pj,k([ysj+k;ysj+k′])−sg⁡(ysj+k+1)∥22L_}
==============================================================

\frac
\sum_
w_
\left\|
P_([y_;y'_])
------------

\operatorname{sg}(y_{s_j+k+1})
\right\|_2^2**L**pred=**Z**1j**,**k**∑w**j**,**k**P**j**,**k****([**y**s**j****+**k****;**y**s**j****+**k**′])**−**sg**(**y**s**j+**k**+**1****)2**2**
