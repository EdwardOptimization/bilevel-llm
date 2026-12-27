# `bilevel-llm` Knowledge Wiki · 零 Softmax 连续代谢语言学习与全双工 `StreamLM`

本目录是 `bilevel-llm` 仓库的**单仓实验阶段与版本细节知识库**，隶属四仓联合研究体系（跨仓总纲与对比见旗舰仓 [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up) 总控 Wiki）。本库专门沉淀语言线的**第一性原理代谢目标函数（为何告别 Next-Token Cross-Entropy）、流体/晶体多认知生态、`L1 → L4` 全双工课程与主体分辨实验规范、已披露灰色脚手架清单，以及 `v5 → v13` 逐版本实验卡**。

## 目录结构与职责

- [**`pages/focus.md` · 当前语言主线焦点（`StreamLM v13`）与脚手架账本**](pages/focus.md)：`v13` 演化型戴尔法则加性基尔霍夫 `PV+` 稳态（`1,992 B`）、`N = 80 → 16,384` 全种子零 `g_inh` 饱和与 `L3/L4` 跃迁及 `v14` 方向。
- [**`pages/stages.md` · 代谢语言生存原理、`L1 → L4` 阶段与主体分辨实验规范**](pages/stages.md)：从静态预测下一字到稳态代谢能量守恒 + 做功导出（繁育/在线覆写）的第一性原理推导，以及 `L1..L4` 和 `Arm A / B / C` 说话人分辨对照协议。
- **`notes/` · 带 SHA-256 指纹核验的逐版实验卡**：
  - [`v5-to-v7-bilevel-power-laws.md`](notes/v5-to-v7-bilevel-power-laws.md)：`v5` BPTT → `v6` PGPE → `v7` `1–16 KB` 与 `64×` `D=64→4,096` 物理受限（$y_\infty \le 1.0$）部署幂律及 `Byte-256` `4.432 BPB` 对照；
  - [`v8-metabolic-text-survival.md`](notes/v8-metabolic-text-survival.md)：`v8`（`43e8fa1`）达尔文代谢文本世界生存与 `64×` 零重训扩容——突变后信念覆写 `70.0%–70.2%` 碾压 Next-Token CE（`6.8%`）与 4 层 RoPE Full-KV Transformer（`0.0%`）；
  - [`v9-pure2cell-flow-duplex.md`](notes/v9-pure2cell-flow-duplex.md)：`StreamLM v9`（`91055f0`）无层 `1,120 B` `Pure-2-Cell` 全双工流式语言脑（`L1..L4` × `Arm A/B/C` × `N=80→4,096`）与三处精确物理瓶颈定位；
  - [`v10-calcium-eligibility-sparse-mup.md`](notes/v10-calcium-eligibility-sparse-mup.md)：`StreamLM v10`（`a4fa636`，`1,440 B`）突触前残余钙资格迹 + $\text{Mg}^{2+}$ 去极化门控 + $O(1)$ 神经发生稀疏缩放（`N=80→4,096` `252×` 扩容）与 `L4` 近因泄漏复核补记；
  - [`v11-decrutched-flow-trust.md`](notes/v11-decrutched-flow-trust.md)：`StreamLM v11`（`b28af81`，`1,984 B`）100% 零均值冷启动纯 SiLU + Frey & Morris `S1_ij` 两级行对齐位图（`N=4,096` CPU `9.7×–165×` 提速）与严格零泄漏 3 臂盲审；
  - [`v12-pv-homeostasis-sensory-scaling.md`](notes/v12-pv-homeostasis-sensory-scaling.md)：`StreamLM v12`（`0a82f38`，`1,984 B`）局部非负 `PV+` 胞体分流稳态彻底切除全局 `N_hid` 拐杖（`0` 次 `N_hid` 读取）、补全双耳 `[56..59]→皮层` 投射、主线 `Arm C × 3 籽` `1,020×` (`N=80→16,384`) 扩容与 `N=4,096` 冠军脑 `1,641.1 B/s` (`30.3×` vs `v10`, `3.11×` vs `v11`) 纯 CPU 吞吐；
  - [`v13-evolved-pv-2hop-rescue.md`](notes/v13-evolved-pv-2hop-rescue.md)：`StreamLM v13`（`1,992 B`）演化型戴尔法则阿德里安全或无尖峰计数加性基尔霍夫 `PV+` 稳态（`pv_p[0..1]`，`0` 次 `N_hid` 读取、彻底消除低 `th` 饱和与 `0.90/12.5/0.02` 手工常数）、`L3 2-hop` 升至 `11.7%`（`2.25×` vs `v12`）、`L4` 零泄漏信任 `27.5%`（`5.9×` vs `v12`）、`N = 16,384` 将 `actH` 压至 `23.4`（较 `v11` 收紧 `3.26×`，全籽 `g_inh = 0.97..1.73` 零饱和），并暴露 `N >= 4,096` 米尔斯比脉冲幅值衰减作为 `v14` 精准靶点。

## 快速只读命令（零第三方依赖）

```bash
python3 -IB wiki/tools/wiki.py focus          # 查看当前语言线焦点与灰色脚手架账本
python3 -IB wiki/tools/wiki.py stages         # 查看代谢语言损失原理与 L1->L4 / Arm A-B-C 规范
python3 -IB wiki/tools/wiki.py notes          # 列出所有版本实验卡及主线判断
python3 -IB wiki/tools/wiki.py notes v8-metabolic-text-survival
python3 -IB wiki/tools/wiki.py search elig    # 多关键词全文交集检索
python3 -IB wiki/tools/wiki.py check          # 校验单 H1、相对链接、SHA-256 指纹与路径卫生
```
