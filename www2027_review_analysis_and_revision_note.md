# WWW 2027（Submission 3903）审稿意见拆解与改稿方案 Note

> **用途**：供下午与导师讨论改稿方向与下一站投稿策略使用。  
> **格式约定**：每条评语严格按 **评语原文 → 这部分我的实际做法 → 可行的修改方案** 三段式整理，并标注修改优先级（`P0` 核心硬伤 / `P1` 重要补强 / `P2` 呈现与加分项）。

---

## 0. 整体诊断与下午讨论决策清单

### 0.1 审稿分数概览

| 审稿人 | Rating | Confidence | 核心态度与主要扣分点 |
| :--- | :---: | :---: | :--- |
| **A1mh** | **5** (Marginally below) | **5** | 最懂技术细节。直击评测构造（全量偏序、无反事实）、训练集统计泄漏/不公平对比、优化目标与评测指标 1-to-1 对应、时间分支未控、重复访问被挤占、开销未测全。 |
| **vrRM** | **3** (Clear rejection) | **4** | 质疑核心叙事与因果逻辑：动机（个性化行程规划）与评测（群体分布保真）割裂；测试约束直接从真实测试轨迹抽全量偏序；“加约束为何反而提升群体分布保真”说不通。 |
| **ZwKo** | **3** (Clear rejection) | **4** | 按 Industry Track 标准严审：缺真实工业数据与落地原型、算法偏模块化组合（CDD + 能量 + 解码 + 精炼）、缺少下游业务闭环验证。 |
| **BwqU** | **6** (Marginally above) | **3** | 认可问题与工程价值。扣分在：无开源代码、无 Case Study、Intro 第 3 段与图 1 逻辑不清、仅 2 个城市（点名问为何不做 Tokyo）。 |

### 0.2 五大核心病因

1. **Track 错配（表单误选 `Industry Paper: Yes`）**：稿件按 Research 风格撰写（公开数据集 + 方法消融）且选择了 Research 主题，但 OpenReview 表单中误勾了 `Industry Paper: Yes`，导致稿件被标为 Industry Paper 分发，ZwKo 直接按工业落地标准打 3 分。
2. **动机与评测割裂（A1mh 与 vrRM ）**：Intro 讲“稀疏偏序（用户只指定部分先后，其余灵活）”，实验却把真实测试轨迹中**所有**严格偏序对全部抽出作为输入（近乎全序、天然可行、且泄露了真实测试轨迹的类别顺序先验），既没测稀疏/反事实/不可行约束，又造成“加约束反而让群体 JSD 变好”的逻辑悖论。
3. **“直接优化评测指标”与对比不公平（A1mh W3/W4）**：PCDG 在采样与精炼阶段引入了训练集参考分布（`H_train`、高频 POI 池、`top-1000`、`DailyLoc`），且优化目标里的 4 个分布项与 6 个评测 JSD 指标几乎一一对应；而所有 baseline 都未用这些额外信息。
4. **模型机制与效率短板（A1mh Q1/Q2/Q3 + ZwKo W2）**：时间分支完全冻结可能导致时段-类别错配；定长序列硬塞存在性能量可能挤掉自然重复访问；5,000 次 SGD 更新的描述有歧义，且缺少完整栈相对 JointGen 的端到端耗时测量；整体架构容易被看作“现有模块拼装”。
5. **实验完整度与可视化不足（ZwKo W3 + BwqU W1–W4）**：缺下游效用闭环（如 TSTR 推荐、区域负载仿真）、缺第 3 个城市（本地已有 `data/Tokyo/Tokyo.pkl`）、缺真实样本 Case Study 与匿名代码仓。

### 0.3 下午建议与导师优先拍板的 4 个问题

> [!IMPORTANT]
> 1. **下一站目标 Venue 定位**：本次属于表单误选 `Industry Paper: Yes` 导致的误判；下一站明确投纯 **Research Track**（如 KDD Research / SIGSPATIAL / CIKM / AAAI / VLDB / TKDE）且表单务必选 `Industry Paper: No`，彻底消除 ZwKo W1 的错配问题。
> 2. **评测协议重构（核心）**：是否将评测拆为两条清晰轨道——**(a) 稀疏/真实子集偏序**（如抽 $k \in \{1, 2, 3\}$ 条边，真正体现 partial order）与 **(b) 反事实/不可行偏序压力测试**？
> 3. **是否去掉/替换“直接拟合 JSD 评测指标”的后处理项**：为了彻底回应 A1mh W3/W4，是改为**不依赖训练集和评测指标的“单轨迹物理先验 + 同类别 Viterbi 精确精炼”**，还是把“训练集参考分布对齐”改为**所有 baseline 共享的后处理对比 + 引入非优化目标的新指标（如速度合理性、下游推荐效用 TSTR）**？
> 4. **是否补齐时间-类别耦合与 Tokyo 实验**：本地已有 [Tokyo.pkl](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/data/Tokyo/Tokyo.pkl)，且时间-类别耦合可以在不重训骨干的情况下通过**时段-类别相容性能量**或**时间重排/筛选**实现。

---

## 1. Reviewer A1mh（Rating: 5, Confidence: 5）

### A1mh - Weakness 1 `[P0]`
- **评语原文**：
  
  > "The test constraints are based on all strictly ordered pairs of categories in the reference sequence, which is virtually equivalent to specifying a complete category order. This contradicts the paper's rationale for not specifying a complete itinerary."
- **这部分我的实际做法**：
  - 每条测试参考轨迹 $s_{\mathrm{ref}}$ 通过 $\mathbf{M} = \widehat{\mathbf{M}}(s_{\mathrm{ref}})$ 提取**全部**满足 $I_s(a), I_s(b) \neq \varnothing$ 且 $\max I_s(a) < \min I_s(b)$ 的严格偏序对。
  - 对于没有类别交错的常规日常轨迹，这等价于把整条轨迹去重后的类别全序全部传给了模型，确实与 Intro 中“用户只指定局部先后、其余活动自由安排”的 motivation 矛盾。
- **可行的修改方案**：
  1. **构建分层稀疏度偏序评测集（Sparsity Sweep）**：从每条参考轨迹诱导的偏序 DAG 中，不再输入全量边，而是按约束密度采样：
     - **Single-pair / Sparse**：仅随机抽取 $1$ 对或 $2$ 对有向关系（如仅指定 `A ≺ B`，其余类别完全自由）；
     - **Sub-DAG（30% / 50% 边）**：保留部分偏序关系（含分支/不可比节点，真正是非全序的 DAG）；
     - **Full-induced（100% 边）**：仅作为最严苛的极限压力测试（upper bound of constraint density）保留，不再作为唯一主实验。
  2. **补充“自由度/多样性”指标**：在稀疏偏序下，评测同一约束条件多次采样产生的轨迹多样性（如非受约束类别的熵、轨迹 Self-BLEU / 唯一 POI 覆盖率），证明 PCDG 既满足偏序又保留了未指定活动的灵活性。

---

### A1mh - Weakness 2 `[P0]`
- **评语原文**：
  
  > "The constraints are all derived from real-world sequences; they are inherently feasible and consistent with actual behavior. The paper does not test counterfactual, rare, or infeasible user requests, which is precisely its core innovation."
- **这部分我的实际做法**：
  - 仅在两个 OOD 划分的真实测试轨迹上提取 $\mathbf{M}$（NY 通过反转类别偏好划分序列级 OOD，IST 使用历史 OOD 划分）。每条约束矩阵本身都来自真实发生过的轨迹，因此天然可行且符合现实规律。
  - 没有测试**反事实（counterfactual）**以及**不可行（infeasible，如含环 $A\prec B \prec A$ 或必填类别数超过序列长度 $n$）**的用户请求；而对于**低频罕见（rare）**，NY/IST 的 OOD 划分虽已包含部分低频/反转偏好偏序，但未严格保证所有偏序对在训练集中零出现，也未按频次分层评测。
- **可行的修改方案**：
  1. **新增 2 类压力测试基准（Controlled Stress Tests）**（若需彻底覆盖 rare，可再补充训练共现频次底部 10% 的罕见对分层评测）：
     - **反事实约束（Counterfactual）**：统计训练集中强单向偏好对（如 $P(A\prec B) > 0.8$，例如“早通勤 → 晚餐饮”或“观光 → 购物”），在测试时强制反转要求 $B\prec A$，对比 PCDG 与重训模型 `PO-CFG`（由于训练分布几乎没见过 $B\prec A$，`PO-CFG` 会严重失效，这正是 training-free 方法的核心优势！）。
     - **不可行/过约束检测（Infeasible）**：
       - 在进入扩散采样前增加**轻量级前置可行性校验模块**（拓扑排序检测环路 + 计算必填唯一类别数 $|\mathrm{dom}(\mathbf{M})|$ 是否超过时间分支生成的序列长度 $n$）；
       - 若超长，支持两种明确策略：**拒绝并提示不可行**，或**基于时间分支重采样长度 $n \ge |\mathrm{dom}(\mathbf{M})|$ 的序列**（这也能顺带大幅降低目前 NY 11.28% 的残余违约率！）。

---

### A1mh - Weakness 3 `[P0]`
- **评语原文**：
  
  > "PCDG uses the reference distribution of the training set and popular POIs during sampling, while none of the other baselines utilize this additional information."
- **这部分我的实际做法**：
  - 在 [method.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/method.tex#L134-L173) 和 [method.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/method.tex#L208-L237) 中，PCDG 使用了三处训练集统计信息：
    1. 投影阶段的距离直方图 $H_{\mathrm{train}}$（Eq. 6）与末端几何精炼的距离/半径直方图（Eq. 9），用于优化 `Distance` 与 `Radius`；
    2. 分布校正阶段的训练集 `top-1000` POI 频次与 `DailyLoc` 分布（Eq. 7），用于优化 `DailyLoc` 与 `G-RANK`；
    3. 精炼候选池中加入了 8 个训练集最高频同类别 POI（Stage e），用于优化 `G-RANK`。
  - 而对比基线 `JointGen`、`PostSwap`、`EnergyGuide`、`PO-CFG` 均未使用任何训练集统计参考或高频 POI 候选池。
- **可行的修改方案**：
  1. **控制变量公平对比（Fairness Alignment）**：
     - 将 PCDG 拆分为两个清晰的层次汇报：**Pure Training-Free（无训练集分布对齐，即只用冻结模型自身的概率与物理距离先验）** 与 **+ Plug-in Spatial Refinement**；
     - 同时把相同的末端精炼模块（Same-Category Geometry Refinement）作为通用插件分别加到 `PostSwap` 和 `PO-CFG` 上（形成 `PostSwap+Geo`、`PO-CFG+Geo`），证明即便给 baseline 相同的训练集信息，PCDG 在约束满足与空间连贯性上依然占优。
  2. **去训练集依赖的替代设计**：
     - **核心改动**：推理阶段**不读训练集 `*_train.pkl`**，移除 `Distance KL`、`JSD_top1000 / DailyLoc` 和候选池里的“训练集高频 Top-8 POI”，只使用**冻结骨干 $p_\theta$ + 静态 POI 目录 `(cat, gps)`**。
     - **候选集构造**（每位置至多 $K=32$ 个同类别 POI）：`原 POI (1) + 冻结模型 t=0 打分 Top-15 + 空间近邻 Top-16`。
     - **单轨迹目标函数**（0 评测指标重合）：
       $$\min_{l_1 \in \mathcal{C}_1, \dots, l_n \in \mathcal{C}_n} \sum_{i=1}^{n} \underbrace{-\log q_i(l_i)}_{\text{模型自身似然}} + \sum_{i=1}^{n-1} \Big[\underbrace{\gamma_{\mathrm{spd}}\,\mathrm{ReLU}(v_{i,i+1} - v_{\max})^2}_{\text{速度可达性惩罚}} + \underbrace{\gamma_{\mathrm{dist}}\,\log(1 + d(l_i, l_{i+1}))}_{\text{对数步距平滑}}\Big]$$
       其中 $v_{i,i+1} = d_{\mathrm{Hav}}(l_i, l_{i+1}) / \max(t_{i+1}-t_i, \Delta t_{\min})$。
     - **精确求解**：链式图模型直接用 **Viterbi 动态规划** 求全局最优解，替代原有的 200 步 Adam + 8 路径软直方图拟合。
     - 好处：
       1. **公平性（回应 A1mh W3）**：零训练集统计/热门池依赖，与 baseline 信息完全对等；
       2. **无指标拟合（回应 A1mh W4）**：目标函数不含任何评测 JSD；

---

### A1mh - Weakness 4 `[P0]`

- **评语原文**：
  
  > "The correction terms (KL, top-1000 JSD, and DailyLoc JSD) correspond almost one-to-one with the JSD metrics used for evaluation. Therefore, the improvement in fidelity is questionable."
- **这部分我的实际做法**：
  - 评测的 6 个分布指标是 `Distance`、`Radius`、`CategoryTransition`、`DailyLoc`、`Category`、`G-RANK`（[experiments.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/experiments.tex#L40-L47)）。
  - 而 PCDG 的目标函数中直接加入了 `Distance KL`（Eq. 6）、`Distance JSD` 和 `Radius JSD`（Eq. 9），以及 `top-1000 JSD`（对应 G-RANK）和 `DailyLoc JSD`（Eq. 7）。6 个评测指标中有 4 个被直接写进了优化目标，确实存在“面向评测指标调优（metric hacking）”的嫌疑。
- **可行的修改方案**：
  1. **剥离“与评测指标同构”的优化项**：
     - 采用 A1mh W3 的“去训练集 Viterbi 精确精炼”方案，彻底移除 `Distance KL`、`Distance/Radius JSD` 及 `top-1000 / DailyLoc JSD`；物理超参（$v_{\max}, \gamma_{\mathrm{spd}}, \gamma_{\mathrm{dist}}$）在独立验证集上粗选并附敏感性分析，杜绝变相拟合评测 JSD。
  2. **引入完全未进入优化目标的独立评测指标（Orthogonal Metrics）**：
     - **微观物理合理性**：相邻签到速度合理率（plausible travel speed rate，如 $<80\text{ km/h}$）、回访率（revisit ratio）、轨迹自交/折返率；
     - **下游任务效用（TSTR）**：用合成轨迹训练下一个 POI 推荐模型（如 DeepMove / STAN / GETNext），在真实测试集上测 Acc@1 / Acc@5 / MRR；

---

### A1mh - Question 1 `[P1]`
- **评语原文**：
  
  > "The time branch is completely uncontrolled; after adjusting the order of categories, activities and time slots may no longer match."
- **这部分我的实际做法**：
  
  - [method.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/method.tex#L122) 明确写明时间分支保持不变（`the temporal branch is unchanged`），且最终配置 $(\rho, \lambda, \beta)=(0.5, 0, 1)$ 中关闭了小时×类别正则项（$\lambda=0$）。因此强制把某些类别提前或推后时，可能把“夜店/晚餐”塞进早晨时间槽，或把“上班/早餐”推到深夜。
- **可行的修改方案**：
  1. **量化诊断现有错配程度**：先在现有生成结果上计算一个新指标——**Time-Category Compatibility（如条件对数似然 $\frac{1}{n}\sum_i \log p_{\mathrm{train}}(k_i \mid h_i)$ ）**，摸清当前问题有多严重。
  2. **Training-Free 时段-类别相容性能量（最小改动）**：
     - 在投影阶段（Eq. 5）加入一个**事件级时段相容性先验项** $g^{\mathrm{time}}(\mathbf{y}) = -\sum_{l \in \mathcal{P}_k} \sum_a \pi_l^{\mathrm{cat}}(a) \log p(a \mid \mathrm{hour}(t_l))$（其中 $p(a \mid h)$ 可直接由冻结模型无条件先验或目录营业/活跃时段估计），这样在满足 $a \prec b$ 的同时，投影会自动把 $a$ 放在与 $t_l$ 更匹配的早时段位置、把 $b$ 放在晚时段位置，而不是随意塞到不合理的时间槽。
  3. **进阶方案（联合时间微调 / 候选时间流筛选）**：
     - 由于时间点过程采样极快，可对每条条件先并行采 $M$（如 $M=4$）组候选时间戳 $t^{(m)}_{1:n}$，根据偏序所需类别的典型活跃时间窗（如 $\mathbb{E}[t\mid a] < \mathbb{E}[t\mid b]$）挑选最匹配的一组时间序列（同时保证长度 $n \ge |\mathrm{dom}(\mathbf{M})|$），再跑空间离散扩散。无需重训，且能显著提升时空一致性。

---

### A1mh - Question 2 `[P1]`

- **评语原文**：
  
  > "The presence of energy forces the required categories into a fixed-length sequence, crowding out what would otherwise be natural repeated visits. Could this be the reason for the deterioration in the New York category shift?"
- **这部分我的实际做法**：
  - 在 [method.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/method.tex#L75-L76) 中，存在性能量 $g^{\mathrm{ex}}_{(a,b)} = \mathrm{ReLU}(1-\sum_l P^A_l) + \mathrm{ReLU}(1-\sum_l P^B_l)$ 在冻结的固定序列长度 $n$ 内硬塞所有受约束类别。
  - 在 New York 上，`CategoryTransition` JSD 从 JointGen 的 `0.0070` 恶化到 `0.0183`（[stagewise.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/tables/stagewise.tex#L44-L48)），论文只承认了现象，未做机理分析。
- **可行的修改方案**：
  1. **立即做误差归因实验（几分钟可出结果）**：
     - 统计 NY 和 IST 生成轨迹与真实轨迹的**自转移比例（self-transition rate，$k_i = k_{i+1}$）**、**序列长度 $n$ 与必填类别数 $|\mathrm{dom}(\mathbf{M})|$ 的差值（slack = $n - |\mathrm{dom}(\mathbf{M})|$）**；
     - 按 `slack` 分桶（如 `slack ≤ 1` vs `slack ≥ 3`）对比 `CategoryTransition` JSD。如果 `slack` 很小的桶里自转移暴跌、JSD 飙升，就能直接验证 A1mh 的洞见！
  2. **从根源缓解机制**：
     - **与 W1 联动**：当评测改回**稀疏偏序**（而非把全量类别都塞进 $\mathbf{M}$）时，`slack` 自然变大，不再挤占自然重复访问；
     - **与 Q1 联动**：采样前若 $n$ 过小（如 `slack` 过紧），允许时间分支拒绝采样至合理长度，从机制上避免把 5 个类别硬塞进长度为 5 的序列里。

---

### A1mh - Question 3 `[P1]`
- **评语原文**：
  
  > "Each controlled step requires 5,000 SGD updates, but the overhead of the complete process relative to the backbone has not been measured. What is the actual efficiency?"
- **这部分我的实际做法**：
  - **存在严重的文本表述歧义**：[experiments.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/experiments.tex#L19-L21) 写了 `every fourth step in the final 40 reverse steps: 10 outer by 50 inner iterations (5,000 updates per active batch)`。实际上每个受控步是 $10 \times 50 = 500$ 次 SGD 更新，10 个受控步合计才是 5,000 次；原文括号的位置让审稿人误以为每一步就要跑 5,000 次！
  - **完整耗时确实没测全**：[cost.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/tables/cost.tex) 仅测了 `Full+Geo` 相对 `PCDG-P (Full)` 的增量（+3.35%~3.98%），未测 `PCDG` 相对 `JointGen` 的端到端时间倍数，也未汇报 `PO-CFG` 的训练 GPU 小时数。
- **可行的修改方案**：
  1. **修正表述并补齐完整耗时基准表**：
     - 明确写清是“10 个受控步 × 10 outer × 50 inner = 每受控步 500 次、全过程累计 5,000 次轻量级 logit 梯度更新（不经过 Transformer 骨干反向传播！）”；
     - 在同一张 GPU 上实测并列出 **端到端每 64 条轨迹耗时 & 单条轨迹毫秒数**：`JointGen`、`PostSwap`、`EnergyGuide`、`PO-CFG`（含 1000 epoch 训练时间 + 推理时间）、`PCDG-P`、`PCDG-PD`、`PCDG (Full)`。
  2. **大幅提速优化（把效率从弱点变亮点）**：
     - 开启**按行早停（per-sample early stopping）**（代码 [constraint_projection.py](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/constraint_projection.py#L445) 里其实已有 `early_stop`，论文正式实验为了定预算把它关了）：一旦某条样本硬违约 $\hat{\delta} = 0$，立即冻结该行不再更新；
     - 做一条 **SGD 预算（如 50 / 100 / 250 / 500 次/步）vs. OVR vs. 耗时** 的 Pareto 曲线，展示用更少步数（例如 100~200 步 + early stop）就能达到几乎相同的约束满足率，大幅压缩相对 JointGen 的推理开销。

---

## 2. Reviewer vrRM（Rating: 3, Confidence: 4）

### vrRM - Weakness 1 & Question 1 `[P0]`
- **评语原文**：
  > **W1**: "The authors state that 'Beyond statistical fidelity, itinerary planning and personalized tour-package generation require control over the relative order of activities. Users may specify sightseeing before shopping while leaving dining flexible, rather than prescribing a complete activity sequence.' However, it remains unclear in what practical scenarios synthetic POI sequence generation requires explicit control over the relative order of activities. If the intended applications are itinerary planning and personalized tour-package generation, why do the authors primarily focus on population-level distributional fidelity rather than personalized mobility modeling, prediction, or planning?"
  > **Q1**: "In what practical scenarios does synthetic POI sequence generation require explicit control over the relative order of activities, and why is population-level distributional fidelity particularly relevant to applications such as itinerary planning and personalized tour-package generation?"
- **这部分我的实际做法**：
  - [intro.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/intro.tex#L4-L25) 第 1 段讲的是“隐私保护合成轨迹、推荐系统压力测试、LBS 服务仿真（需要群体统计保真度）”，第 2 段却突然用“个性化行程规划（itinerary planning）和旅游套餐生成（personalized tour-package generation）”来解释为什么需要偏序控制。
  - 这导致故事线严重分裂：如果是做个性化行程规划，审稿人自然期待你测用户偏好匹配度、行程合理性/满意度，而不是测 6 个群体层面的 JSD。
- **可行的修改方案**：

  - **聚焦“可控群体轨迹仿真 / 场景压力测试”，删除“个性化行程规划”举例**：
    - 把应用场景统一为 **“基于行为规则的合成移动数据生成与 LBS 场景仿真（Scenario-based Synthetic Mobility Simulation / What-if Stress Testing）”**。
    - 真实落地场景举例：
      1. **大型活动/节假日/新商圈人流仿真**：例如演唱会/展会影响下，大量游客遵循“场馆观演 → 餐饮/夜经济”或“景点 → 商圈”的偏序规则，但具体去哪家店、中间穿插什么活动仍需服从城市真实群体移动规律（距离、半径、时空热力分布）；
      2. **隐私脱敏合成数据发布与子群体定向扩增（Targeted Data Augmentation）**：为缓解稀疏行为模式（长尾活动顺序）的数据不足，按指定活动偏序合成增强轨迹，同时必须保持与真实城市群体一致的宏观空间/访问分布，否则训练出的下游推荐/预测模型会产生分布偏移。
    - 这样**“偏序控制 + 群体统计保真度”**就形成了完全自洽的逻辑闭环！

---

### vrRM - Weakness 2 & Question 2 `[P0]`
- **评语原文**：
  > **W2**: "In the introduction, the authors use itinerary planning and personalized tour-package generation as examples to illustrate that users may specify the relative order of certain activities while allowing flexibility in the scheduling of others. However, in the experiments, the authors extracted all partial-order relations that satisfied the defined conditions from real-world test trajectories and used them as generation conditions. This means that the provided partial-order constraints naturally align with the activity sequences observed in the real-world trajectories."
  > **Q2**: "Given that the partial-order constraints used in the experiments are directly extracted from ground-truth trajectories, how would the proposed framework perform when users specify only a subset of the observed activity-order relations or impose new constraints that differ from the original activity sequences?"
- **这部分我的实际做法**：
  
  - 与 A1mh W1/W2 相同：实验仅使用了从真实测试轨迹中提取的全量严格偏序矩阵，没有评估稀疏子集约束或与原轨迹不同的新约束。
- **可行的修改方案**：
  - 与 A1mh W1/W2 的方案完全合并执行：
    1. **稀疏子集实验**：对测试集偏序做 1-pair / 2-pair / 30% / 50% / 100% 边采样，汇报不同稀疏度下的 OVR、Coverage、分布保真度与自由活动多样性；
    2. **新约束/反事实实验**：构造与原轨迹顺序相反或原轨迹中未出现的偏序约束，验证模型在“偏离原始参考轨迹”的新请求下依然能高成功率满足约束且保持空间轨迹连贯（不出现跨城折返）。

---

### vrRM - Weakness 3 & Question 3 `[P0]`

- **评语原文**：
  > **W3**: "It remains unclear why introducing partial-order constraints in POI sequence generation improves distributional fidelity at the population level. Satisfying a specified sequence of activities does not necessarily mean that the model can generate trajectories that better align with real human mobility behavior."
  > **Q3**: "Why should introducing partial-order constraints into POI sequence generation improve population-level distributional fidelity, given that satisfying a specified activity order does not necessarily lead to more realistic human mobility behavior?"
- **这部分我的实际做法**：
  
  - 论文在 Abstract 和 [experiments.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/experiments.tex#L101-L108) 中把“PCDG 在 Istanbul 上 6/6 JSD 优于无约束 JointGen、在 NY 上 4/6 优于 JointGen”作为核心贡献宣传，但没有从机理上解释为什么。
  - **客观真相（必须正视）**：之所以比无约束 `JointGen` 的 JSD 更低，原因有二——(1) 实验把真实测试轨迹的全量偏序喂给了 PCDG，这本身就是一种**信息不对称的 oracle 先验**（特别是在 OOD split 下，无约束骨干只能按训练分布采样，而 PCDG 拿到了测试集轨迹的真实类别顺序）；(2) 末端精炼直接针对 Distance / Radius / DailyLoc / G-RANK 的训练集分布做了显式对齐。
- **可行的修改方案**：
  1. **修正核心论点（Claim Calibration）**：    
     
     - **不再宣称“偏序约束本身能提升无条件群体分布保真度”**，而是将核心主张修正为：**“强偏序控制通常会破坏空间现实性（如 `PostSwap` / `PCDG-PD` 导致跨区跳变、Distance/Radius 恶化），而 PCDG 通过语义-空间解耦与单轨迹物理 Viterbi 精炼，在满足约束的同时最大程度维持/恢复空间保真度（Pareto 占优 / 最小保真损失）”**。
     
  2. **按两类评测场景分别对齐因果逻辑**（与 A1mh W1/W2、vrRM W1 联动）：
     
     - **场景 A（OOD 目标域稀疏偏序仿真）**：明确说明此时约束代表目标场景的真实宏观行为规则（如节假日/商圈人流规律），其提供的是**条件纠偏信息**；并在消融中把“条件信息带来的类别对齐”与“Viterbi 物理精炼带来的空间恢复”分开汇报，避免因果混淆。
     - **场景 B（反事实/人工新规则仿真）**：明确指出此时群体类别/转移分布**理应**随用户规则偏离历史测试集，不再强求全局类别 JSD 变低，而是改评**局部时空物理合理性**（如相邻速度合理率、局部步距紧凑度），证明在全新规则下生成的轨迹依然符合真实人类移动规律。

---

## 3. Reviewer ZwKo（Rating: 3, Confidence: 4）

### ZwKo - Weakness 1 & Question（前半） `[P0 / Track 决策]`
- **评语原文**：
  > **W1**: "Insufficient industrial attributes and lack of real-world implementation: As an Industry track submission, the entire paper uses only public academic datasets for simulation verification. It fails to provide engineering implementation cases in real business scenarios or explain how this framework empowers industrial settings. The actual contribution at the industrial level is not clearly demonstrated."
  > **Q (Part 1)**: "This paper was submitted to the WWW Industry track, which emphasizes practical industrial value. However, the entire paper conducts experiments based solely on public datasets and lacks real-world business scenarios. How do you plan to implement this PCDG framework in a real industrial setting? Have you conducted any small-scale business prototype validation?"
- **这部分我的实际做法**：
  - 原稿原本按 Research Track 撰写（见 [main.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/main.tex#L1) 与 [REGISTRATION.md](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/REGISTRATION.md#L77)），提交时主题也选在 Research Track（`Web Mining, Multimedia and Multilingual Content Analysis`），但 OpenReview 表单中**误选了 `Industry Paper: Yes`**，导致审稿人将其按 Industry Track 标准评审。
  - 全文仅使用 Foursquare 公开学术数据集（Istanbul、New York），没有任何企业真实业务日志、线上部署或原型系统验证。
- **可行的修改方案**：
  1. **最直接有效的方案：下一站投纯 Research Track 且表单严格选 `Industry Paper: No`**（如 KDD Research、SIGSPATIAL、CIKM、AAAI、ICDE/VLDB 或 TKDE），彻底避开“必须有真实企业线上部署与商业收益”的硬门槛。
  2. **如果未来仍考虑应用/工业 Track**：必须补充一个可交互的轻量级 **What-if 仿真原型系统演示 + 端到端吞吐/显存/并发延迟压测**，最好结合真实地图 API/POI 营业时间约束做城市级仿真案例，但这需要较多工程投入，性价比不如纯 Research Track。

---

### ZwKo - Weakness 2 `[P1]`

- **评语原文**：
  
  > "Incremental/Combinatorial Innovation: The overall approach involves reusing the Augmented Lagrangian projection concept on top of an existing frozen discrete diffusion backbone, adding a new energy function adapted for trajectory scenarios, and then layering on decoding and post-spatial refinement modules. This leans toward the combinatorial adaptation of existing technologies, with limited fundamental algorithmic innovation."
- **这部分我的实际做法**：
  
  - 在 [method.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/method.tex) 中，PCDG 确实按“冻结骨干 → CDD 式 ALM 投影 → 类别一致解码 → 末端几何精炼 → 分布校正”线性堆叠呈现；尤其是 Stage (d)→(e) 同时叠加了训练集高频 POI 池和多项 JSD 补丁，工程拼凑感较重。
- **可行的修改方案**：
  1. **用“去训练集 Viterbi 精确精炼”替换原 Stage (d)/(e) 补丁（实质算法升级，与 A1mh W3/W4 联动）**：

     彻底移除训练集 `Distance KL`、`top-1000 / DailyLoc` JSD 和热门 POI 池，将末端优化升级为**同类别候选图上的单轨迹 Chain-MAP 精确求解（Viterbi 动态规划）**，使整个框架收敛为干净、无外挂统计的三步闭环：**偏序投影 → 类别一致解码 → 精确物理 Viterbi 精炼**。

  2. **重构理论叙事：从“模块拼装”升维为“分层因子化约束采样（Hierarchical Factorized Constrained Sampling）”**：

     - 依托轨迹的天然分层结构 $p(t, k, l) = p(t)\cdot p(k\mid t)\cdot p(l\mid k, t)$，先明确给出单一扩散引导（如直接套用 CDD）在离散轨迹上的**三个缺陷**：(i) 仅有顺序约束会通过省略类别来“逃避惩罚”，导致缺少必填类别；(ii) 双段独立采样导致类别 token 与 POI 实际目录类别不一致；(iii) 强行改变类别序列会破坏原本的时空可达性（产生跨区折返）。
     - 将 PCDG 的三个组件统一表述为针对这三个缺陷的**分层解耦求解器**（逐一对应）：
       - **针对缺陷 (i) → 语义层（$p(k\mid t)$）：顺序+存在性联合 ALM 投影**。通过将跨位置顺序能量 $g^{\mathrm{ord}}$ 与存在性能量 $g^{\mathrm{ex}}$ 耦合进 KL 锚定投影，从目标函数上封死“靠省略必填类别实现零违约”的退化解，确保必填类别既出现又有序；
       - **针对缺陷 (ii) → 语义-实例接口层（$p(l\mid k)$）：共享 Gumbel 噪声的类别一致解码**。在同类别 POI 子集 $S_l$ 上复用同一份 Gumbel 噪声重采样 $\arg\max_{v\in S_l}(\tilde{z}_{lv}+g_{lv})$，将类别层控制无损传递到实际 POI；满足**条件精确采样性**（严格等价于从截断条件分布 $p(v \mid v \in S_l)$ 精确采样）与**最小扰动耦合性**（原本类别一致的 POI 保持不变）；
       - **针对缺陷 (iii) → 空间层（$p(l\mid k, t)$）：同类别时空 Viterbi 精确精炼**。在已实现类别不变的前提下，基于冻结模型似然与速度/步距物理先验重选 POI，修复跨区跳变；满足**全局精确最优**（$O(nK^2)$ 内求得单轨迹精确最优解）与**约束不变性**（数学上严格保持 5 项偏序约束指标恒等不变）。

     

---

### ZwKo - Weakness 3 & Question（后半） `[P0/P1]`
- **评语原文**：
  > **W3**: "Lack of downstream closed-loop simulation and incomplete logic chain: The paper only evaluates the constraint compliance and distributional similarity of the generated trajectories themselves. It fails to integrate the generated simulation check-in data into downstream business processes for verification. There is no explanation of what specific downstream tasks these synthetic data can actually solve, leaving the link from 'generation' to 'application' incomplete."
  > **Q (Part 2)**: "The paper mentions that synthetic trajectories can be used for location-based service simulation and stress testing. However, the evaluation only focuses on constraint satisfaction and distribution similarity of the generated trajectories. Could you elaborate on which downstream industrial business processes the simulated check-in data is intended to be integrated into, and how you plan to demonstrate that it brings actual business benefits?"
- **这部分我的实际做法**：
  
  - 实验仅停留在合成轨迹自身的统计分布（6 个 JSD）和约束满足率（5 个指标）上，没有任何下游任务评测（Limitations 中也坦承 `recommendation utility, and formal privacy remain open`）。
- **可行的修改方案**：
  - 哪怕转投 Research Track，补上 **1~2 个轻量级下游闭环评测** 也会极大提升论文说服力（且能同时回应 A1mh W4 “不直接优化评测指标” 的质疑）：
    1. **下游任务 1：TSTR（Train on Synthetic, Test on Real）下一 POI 推荐 / 数据增强**：
       - 用轻量级标准推荐模型（如 GRU4Rec / SASRec / DeepMove），对比：(i) 仅用真实训练集、(ii) 真实训练集 + 无约束 JointGen 合成数据、(iii) 真实训练集 + PCDG 按目标场景偏序合成数据，在 OOD 测试集（或特定目标行为子群体）上的 `Acc@5 / NDCG@5 / MRR` 提升。
    2. **下游任务 2：LBS 区域负载/热度压力测试仿真（What-if Load Simulation）**：
       - 设定一个具体的业务场景（如“假设周末观光→餐饮客流比例提升”），用 PCDG 生成该规则下的城市合成轨迹，统计各商圈/POI 网格的峰值访问负载变化，与 `PostSwap`（空间失真导致负载预测畸变）对比，闭合“生成 → 应用”的逻辑链。

---

## 4. Reviewer BwqU（Rating: 6, Confidence: 3）

### BwqU - Weakness 1 `[P1]`
- **评语原文**：
  
  > "The source code is not publicly available, which limits the reproducibility of the proposed method."
- **这部分我的实际做法**：
  
  - 投稿时未附匿名代码仓库链接，仅在正文和附录给出了算法伪代码与超参设置。
- **可行的修改方案**：
  
  - 整理一份干净的独立推理与评测代码包（剥离内部日志、本地路径、实验历史脚本），上传至 **Anonymous GitHub**（如 `anonymous.4open.science`），在 Abstract / Introduction 末尾放匿名链接，并附一键复现脚本与 `README.md`。

---

### BwqU - Weakness 2 `[P1]`
- **评语原文**：
  
  > "The paper lacks case studies of generated sequences, which makes it difficult to visually assess the advantages of PCDG over existing methods in terms of activity-order control and spatial coherence."
- **这部分我的实际做法**：
  
  - 正文中的 Figure 1（[postswap-pcdg.pdf](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/figures/postswap-pcdg.pdf)）是手绘示意图，且图注明确写了 `illustrative, not measured samples`。全文没有任何来自真实数据集的生成轨迹可视化案例。
- **可行的修改方案**：
  - 从 Istanbul 和 New York 测试集中挑选 **2~3 个代表性真实样本**（包含 1 个常规稀疏偏序 + 1 个反事实/OOD 偏序），在同一张真实城市底图（或经纬度投影图）上并排绘制 `JointGen`、`PostSwap`、`PO-CFG`、`PCDG-PD`、`PCDG` 生成的真实轨迹：
    - 标注每个签到的时间戳、类别标签、实际 POI 类别、累计移动距离与偏序满足情况；
    - 直观展示：(a) `JointGen` 漏掉必填类别或顺序颠倒；(b) `PostSwap` 强行重排导致跨区长距离折返；(c) `PCDG` 在满足偏序的同时选出空间紧凑的同类别 POI。

---

### BwqU - Weakness 3 & Question 1 `[P1]`
- **评语原文**：
  > **W3**: "The introduction is not clear enough. In particular, the discussion of the limitations of existing methods in the third paragraph is difficult to follow. The differences between the existing methods and the proposed approach, illustrated in Figure 1, and the underlying issues that these differences aim to address, are not explained well enough."
  > **Q1**: "Regarding W3, can the authors provide a clearer explanation of the limitations of existing methods, and how these differ from PCDG?"
- **这部分我的实际做法**：
  
  - [intro.tex](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/paper-www2027/sections/intro.tex#L27-L40) 第 3 段用短短几句话把 Marionette、Geo-Llama、ControlTraj 一带而过，直接跳到 Post-generation reordering，再引出 Figure 1；没有系统拆解现有可控轨迹生成方法的分类与本质局限，Figure 1 也只画了 PostSwap vs. PCDG，没把“训练期条件控制（Retraining / CFG）”和“推理期直接引导（Guidance）”的缺陷一起讲透。
- **可行的修改方案**：
  1. **在 Intro 第 3 段用“三类现有范式 + 一张小对比表”讲清差异**：
     - **范式 1：训练期条件生成（如 Marionette / ControlTraj / PO-CFG）** → 需提前枚举约束并重训，无法零样本泛化到新的/反事实偏序组合；
     - **范式 2：生成后重排（Post-hoc Reordering / PostSwap）** → 无法补全缺失的必填类别，且保留原 POI 强行换序会破坏空间连贯性（如图 1a）；
     - **范式 3：朴素梯度引导 / 单纯顺序约束（EnergyGuide / Token-only Projection）** → 无存在性约束会触发“省略逃避”，且双段离散生成中类别 token 与 POI 目录类别可能脱节。
  2. **升级 Figure 1**：把 Figure 1 改成更清晰的对比图（或配一张 4 列的范式对比小表：Training-Free? / Handles Omission? / Category-POI Consistent? / Spatial Coherence?），让审稿人一眼看懂 PCDG 解决的到底是哪三个真问题。

---

### BwqU - Weakness 4 & Question 2 `[P1]`
- **评语原文**：
  > **W4**: "The experiments are conducted in only two cities. The limited number of datasets and experimental scenarios makes it difficult to fully validate the generalizability of the proposed method."
  > **Q2**: "Regarding W4, the Tokyo dataset[1] is publicly available and representative. Can the authors explain why this dataset was not considered for evaluating PCDG?"
- **这部分我的实际做法**：
  - 正式实验仅在 Istanbul 和 New York 两个城市进行。
  - **有利条件**：检查本地目录发现 [Tokyo.pkl](file:///d:/桌面/轨迹/轨迹/轨迹生成/实验/original/data/Tokyo/Tokyo.pkl) **已经存在**，说明数据前期已就绪，只是之前受时间和算力限制未能完成 Tokyo 骨干模型训练与全套评估。
- **可行的修改方案**：
  - **补齐 Foursquare Tokyo 作为第 3 个评测城市**（利用已有的 `data/Tokyo/Tokyo.pkl` 走一遍与 NY/IST 完全一致的 OOD 划分、骨干训练、基线与 PCDG 评估）。
  - Tokyo 的 POI 密度、轨道交通结构与活动类别分布与 NY/IST 差异显著，补齐后可构成**跨三大洲（欧/美/亚）三城市基准**，彻底堵死“数据集太少、泛化性不足”的质疑。

---

