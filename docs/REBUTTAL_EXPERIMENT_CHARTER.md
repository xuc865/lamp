# LAMP Rebuttal 实验纲领（写作专用）

**稿件**：LAMP — VISI Major Revision（VISI-D-25-02652）  
**读者**：写作 / 改稿 agent（不需要代码路径；实验数字用 `[FILL: …]` 占位）  
**原则**：修订稿主表数字均来自 **统一 B2N 协议** 下的重跑；勿引用旧稿中 1-shot、1-epoch 或彼此矛盾的超参叙述。

---

## 一、统一说明（全文 rebuttal / 修订稿须一致）

**任务**：Base-to-New（B2N）— 仅在 base 类上训练；分别报告 base 类与 new 类测试表现。  
**主指标**：Harmonic Mean Accuracy（**HM-A**）；辅以 macro-F1（若表格需要）。  
**统一训练设定（主表 Tables 2–7 及绝大部分新实验）**：

- CLIP ViT-B/16；AdamW；学习率 3×10⁻⁴；权重衰减 5×10⁻⁴  
- 训练 **50 epochs**；batch size **32**；prompt 维度 **32**  
- LAMP 模块插入 **第 6–12 层**（默认）  
- Few-shot：**16 shots / class**  
- 长尾不平衡比 **ρ ∈ {10, 20, 50}**  
- **5 次独立运行**（不同随机种子）→ 报告 **mean ± std**

**B2N 十个数据集**：Caltech-101, Oxford Flowers, Stanford Cars, Food-101, FGVC-Aircraft, SUN397, DTD, EuroSAT, UCF-101, ImageNet。

**LAMP 默认机制（需在正文说清）**：Multi-modal Prompt Pool（MPP）+ Modality-Shared Prompts（MSP）+ Load Balancing Optimization（LBO）；检索默认 **仅视觉**；在 new 类 **无标签训练图像** 上对 LBO 做 **transductive 校准**（不用 test 标签）。

---

## 二、实验总览（按审稿人）

| 实验编号 | 回应谁 | 一句话目的 | 建议呈现 |
|----------|--------|------------|----------|
| **Exp-1** | R1-W1 | 新类 LBO 校准 开/关 | 附录表 |
| **Exp-2** | R1-W2 | 检索：视觉 / 文本 / 联合 | 附录表 |
| **Exp-3** | R1-W3（辅） | LBO 专家是否被使用 | 附录图 |
| **Exp-4** | R1-W4, W6 | 统一超参下 **主结果重跑** | **修订主表** |
| **Exp-5** | R1-W5 | CD/DG：1 vs 10 vs 50 epoch | 附录表 |
| **Exp-6** | R1-W6, R2-W2, R3-W4 | 主结果 **mean±std** | 修订主表脚注/列 |
| **Exp-7** | R2-W1 | 小数据集 **10 seeds** 稳定性 | 附录表 |
| **Exp-8** | R2-W2, R3-W4, R1-W6 | 训练/推理时间、显存、参数量 | 附录表（扩展原 Table 7） |
| **Exp-9** | R3-W2 | 特征可视化（t-SNE 等） | 附录图 |
| **Exp-10** | R3-W2 | Head 类 vs Tail 类表现 | 附录图+短表 |
| **Exp-11** | R3-W3 | 插入层：早/中/晚/全部 | 附录表 |
| **—** | R3-W1 | MPP **层内注入**机制说明 | **正文图+段落**（无新数字表） |
| **—** | R1-W3 | LBO **公式与伪代码**修正 | **正文**（无新数字表） |
| **—** | R3-W5 | 代码可获取 | **Cover letter 一句** + 有效链接 |
| **—** | R1 Minor | 符号、缩写笔误 | **改稿即可** |

---

## 三、Reviewer #1

### R1-W1｜B2N 新类 transductive 校准是否公平

**审稿关切**：测试 new 类前，用 new 类无标签 train 集调整 LBO，是否算 test-time adaptation；基线是否也有同样条件。

**安排实验 — Exp-1（LBO 校准消融）**

| 条件 | 说明 |
|------|------|
| A：Calib **On** | 全文默认：new 类测试前做 LBO 校准 |
| B：Calib **Off** | 纯 inductive：不做该校准 |

- 数据集（至少）：Caltech-101, Oxford Flowers, Food-101, FGVC-Aircraft, ImageNet  
- ρ：10, 20；多 seed（与 Exp-4 一致或子集）  
- **占位**：[FILL: Exp-1, HM-A and HM-M, Calib On vs Off, per dataset and ρ]  
- **占位**：[FILL: Exp-1, average ΔHM-A across datasets]

**写作要点**：明确无 test label；Off 为公平 inductive 对照；On 为方法完整设定。基线若无同等模块，在文字中说明，**不声称**已给所有基线做同样 transductive 步骤（除非后续补跑）。

---

### R1-W2｜MPP 检索为何只用视觉

**审稿关切**：强调 multi-modal，但检索只靠 visual cls。

**安排实验 — Exp-2（检索模态消融）**

| 条件 | 说明 |
|------|------|
| Visual-only | 当前方法 |
| Text-only | 仅用文本侧相似度选 prompt |
| Joint | 视觉+文本联合选 prompt |

- 数据集：Caltech-101, Oxford Flowers, Stanford Cars, Food-101, ImageNet 等  
- **占位**：[FILL: Exp-2, HM-A for visual / text / joint, Table row per dataset]  
- **占位**：[FILL: Exp-2, one-sentence conclusion: default visual is best because …]

---

### R1-W3｜LBO 公式与记号

**审稿关切**：b 的维度、Eq.(8)–(10) 索引混乱；要伪代码。

**安排 — 以改稿为主，Exp-3 为辅**

**正文必须改（无表号）**  
- 声明实现：**b ∈ ℝ^M**（每个 expert 一个标量偏置），非 ℝ^{M×D}  
- 增加 **Algorithm 1**：LBO 前向、训练更新、new 类校准流程  
- 澄清 similarity loss：对 **层取 mean**（与实现一致）

**安排实验 — Exp-3（专家激活，可选图）**  
- 展示训练过程中 **各 LBO 专家被激活频率**，说明无「死专家」  
- **占位**：[FILL: Exp-3, figure caption only — heatmap over epochs/experts]

---

### R1-W4｜超参不一致；主表用的哪套配置

**审稿关切**：正文 batch 128、附录 F9 的 4/32、消融写 dim 64，与 Sec 4.1 的 32 矛盾。

**安排实验 — Exp-4（统一超参主表重跑）**

- **全部 10 个 B2N 数据集** × ρ ∈ {10,20,50} × **5 seeds**  
- 单一配置：见 **第一节「统一训练设定」**  
- **占位**：[FILL: Exp-4, Tables 2–7 — all LAMP cells mean±std]  
- **占位**：[FILL: Exp-4, one table «Unified Hyperparameters for Main Results»]

**写作要点**  
- 64 维仅为 **消融节** 结论，**主表固定 32**  
- F9 中 1 epoch / batch 4 属于 **CD/DG 或其它设置**，见 Exp-5 澄清  
- 修订稿声明：与可重训基线在同一 **epoch / shots / ρ** 协议下对比（若某基线沿用文献设定，脚注单独说明）

---

### R1-W5｜CD/DG 是否只训练 1 epoch

**审稿关切**：Appendix F9 写 max epoch=1，与正文 50–200 epoch 矛盾。

**安排实验 — Exp-5（跨数据集 / 域泛化 epoch 研究）**

| 训练 epoch | 用途 |
|------------|------|
| 1 | 对应 appendix 快速设定 |
| 10 | 中间点 |
| 50 | 与 B2N 主设定对齐 |

- 源域：长尾 ImageNet；**CD**：多个目标分类数据集；**DG**：ImageNet-A / V2 / Sketch / Rendition  
- **占位**：[FILL: Exp-5, CD accuracy vs epoch, table or figure]  
- **占位**：[FILL: Exp-5, DG accuracy vs epoch, table or figure]

**写作要点**：1 epoch 非主文 B2N 设定之笔误；给出 1/10/50 对比说明收敛与公平性。

---

### R1-W6｜缺标准差；效率分析过窄

**安排实验**  
- **Exp-6**：与 Exp-4 相同网格，汇总 **mean ± std**（主表全部 LAMP 及需报告的对比方法）  
- **Exp-8**：扩展效率（见下）

**占位**：[FILL: Exp-6, std for main table key cells]  
**占位**：[FILL: Exp-8, revised Table 7 — multi-dataset]

---

### R1 Minor（仅改稿，无实验）

1. **MMP → MPP** 全文统一  
2. 文本 prompt 记号 **v_K → t_m**（或文内统一符号表）  
3. Eq.(6) 共享 prompt：**v_sh 与 s 一致**  
4. Sec 4.3.2 标题：**K and S**（非 J）  
5. Sec 4.3.7：**β → M**（pool size）

---

## 四、Reviewer #2（总体倾向接收）

### R2-W1｜小数据集不稳定

**安排实验 — Exp-7**

- 数据集：**FGVC-Aircraft, DTD, EuroSAT**  
- **10 次运行**；ρ = 10, 20  
- **占位**：[FILL: Exp-7, mean±std HM-A on three small datasets]  
- **写作**：承认方差较大，用数据说明 LAMP 仍稳定优于强基线或差距可接受

---

### R2-W2｜动态检索的计算开销

**并入 Exp-8**（与 R3-W4、R1-W6 合并写「Efficiency」小节）

**占位**：[FILL: Exp-8, train time / eval time / GPU memory vs Candle, MaPLe, MMA, …]

---

## 五、Reviewer #3

### R3-W1｜MPP 如何计算与注入

**无新数字实验。** 修订稿增加 **机制示意图 + 一段 forward 描述**：

- Prompt **在指定层参与注意力计算**（替换/插入 prompt tokens），**非**仅用预计算特征做离线匹配  
- 说明不同层语义层级不同，故 **按层检索、按层注入**  

**写作**：回应「pre-computed vs injected」疑虑；可引用 Exp-2/11 作为设计合理性补充，**不**用表号冒充直接回答。

---

### R3-W2｜head/tail 如何受益；要可视化

**安排实验 — Exp-9 + Exp-10**

| 实验 | 内容 |
|------|------|
| Exp-9 | 特征空间 t-SNE/UMAP（base vs new；可选 vs 基线） |
| Exp-10 | 按训练频 **Head（前 20%）vs Tail** 的准确率/分离度 |

- 数据集建议：ImageNet, Food-101（至少）  
- **占位**：[FILL: Exp-9, figure — t-SNE]  
- **占位**：[FILL: Exp-10, figure — head vs tail bar chart; optional table]

---

### R3-W3｜为何选部分层插入；为何不 all layers

**安排实验 — Exp-11（层消融）**

| 设置 | 插入层 |
|------|--------|
| Early | 1–6 |
| Mid | 4–8 |
| Late（默认） | 6–12 |
| All | 1–12 |

- **占位**：[FILL: Exp-11, HM-A for early/mid/late/all, averaged or per dataset]

**写作结论（待填数后写死）**：Late 最优；Early 不足；All 易过拟合/噪声。

---

### R3-W4｜复杂度与 Table 7 基线不全

**安排实验 — Exp-8（扩展）**

- 指标：可训练参数量、训练迭代耗时、推理耗时、峰值显存  
- 数据集：多于 EuroSAT（如 Caltech-101, Food-101, ImageNet, Oxford Flowers 等）  
- 方法：LAMP + 文中主要基线（MaPLe, MMA, Candle 等）；**CoOp/CoCoOp** 若无法在相同管线复现，在 rebuttal **文字说明省略原因**

**占位**：[FILL: Exp-8, full efficiency table]  
**正文**：简短 **复杂度讨论**（每 layer 一次 Top-K 检索的开销相对 ViT forward）

---

### R3-W5｜代码链接失效

**无实验数字。** Rebuttal 给出 **有效匿名/正式仓库链接** + 一句「含训练、评估与复现说明」。

---

## 六、建议放入修订稿 / Rebuttal 的图表清单

| 编号 | 实验 | 类型 | 标题示意 |
|------|------|------|----------|
| Table R1 | Exp-4, Exp-6 | 主文/附录 | Revised B2N results (mean±std), unified protocol |
| Table R2 | — | 正文 | Unified hyperparameters for Tables 2–7 |
| Table R3 | Exp-1 | 附录 | Effect of transductive LBO calibration |
| Table R4 | Exp-2 | 附录 | MPP retrieval: visual vs text vs joint |
| Table R5 | Exp-11 | 附录 | Layer insertion ablation |
| Table R6 | Exp-7 | 附录 | Small-dataset stability (10 runs) |
| Table R7 | Exp-5 | 附录 | CD/DG performance vs training epochs |
| Table R8 | Exp-8 | 附录 | Efficiency comparison (extended) |
| Fig R1 | — | 正文 | LAMP forward at one transformer layer (R3-W1) |
| Fig R2 | Exp-3 | 附录 | LBO expert activation |
| Fig R3 | Exp-9 |  appendix | Feature visualization (t-SNE) |
| Fig R4 | Exp-10 | 附录 | Head vs tail performance |

---

## 七、Response Letter 结构建议

1. **AE**：已逐条回应；主结果在统一协议下重跑；新增消融见 Table/Fig R*。  
2. **Reviewer 1**：W1→Exp-1 … W6→Exp-6/8；Minor→改稿列表。  
3. **Reviewer 2**：W1→Exp-7；W2→Exp-8。  
4. **Reviewer 3**：W1→机制图；W2→Exp-9/10；W3→Exp-11；W4→Exp-8；W5→链接。

每条格式：**感谢 → 我们做了什么（实验/改稿）→ 结果 [FILL] → 结论一句**。

---

## 八、占位符命名规范（供批量替换）

```
[FILL: Exp-1, HM-A, Calib On, dataset=Caltech101, rho=10, mean±std]
[FILL: Exp-2, HM-A, joint vs visual, average over datasets]
[FILL: Exp-4, Table2, Stanford Cars, rho=20, LAMP, mean±std]
[FILL: Exp-5, CD, epoch=50, mean over targets]
[FILL: Exp-7, FGVC-Aircraft, rho=10, mean±std, 10 seeds]
[FILL: Exp-8, ImageNet, LAMP train sec/iter, peak GB]
[FILL: Exp-11, late vs all, delta HM-A]
```

实验跑完后，由实验 agent 按 **Exp-编号** 填数，写作 agent **只改文字与表骨架**。
