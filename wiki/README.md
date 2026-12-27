# `bilevel-llm` Knowledge Wiki · 零 Softmax 连续代谢语言学习与全双工 `StreamLM`

本目录是 `bilevel-llm` 仓库的**单仓实验阶段与版本细节知识库**，隶属四仓联合研究体系（跨仓总纲与对比见旗舰仓 [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up) 总控 Wiki）。本库专门沉淀语言线的**第一性原理代谢目标函数（为何告别 Next-Token Cross-Entropy）、流体/晶体多认知生态、`L1 → L4` 全双工课程与主体分辨实验规范、已披露灰色脚手架清单，以及 `v5 → v20` 逐版本实验卡**。

## 目录结构与职责

- [**`pages/focus.md` · 当前语言主线焦点（`StreamLM v20` 教师钳位溢出证伪与 `v21` 洁净四合一综合）与脚手架账本**](pages/focus.md)：`v20` 验真无预筛 `N=256` 屏幕（`P1 step 1 gn=0.17`）并联合 `IFT-7A` 及时止损证伪共享 `C_theta` 下 `(u[OFF_PHON] - x_ext) >= 0.32` 造成的 $\tau+1$ 教师钳位泄漏溢出（`prose_silence 84.5%→0.53%`），直指 `v21` 回归无状态 `cur[OFF_PHON]` + 永久 `Check 10c` 教师钳位零溢出门禁 + 四项已验真升级洁净合流。
- [**`pages/stages.md` · 代谢语言生存原理、`L1 → L4` 阶段与主体分辨实验规范**](pages/stages.md)：从静态预测下一字到稳态代谢能量守恒 + 做功导出（繁育/在线覆写）的第一性原理推导，以及 `L1..L4` 和 `Arm A / B / C` 说话人分辨对照协议。
- **`notes/` · 带 SHA-256 指纹核验的逐版实验卡**：
  - [`v5-to-v7-bilevel-power-laws.md`](notes/v5-to-v7-bilevel-power-laws.md)：`v5` BPTT → `v6` PGPE → `v7` `1–16 KB` 与 `64×` `D=64→4,096` 物理受限（$y_\infty \le 1.0$）部署幂律及 `Byte-256` `4.432 BPB` 对照；
  - [`v8-metabolic-text-survival.md`](notes/v8-metabolic-text-survival.md)：`v8`（`43e8fa1`）达尔文代谢文本世界生存与 `64×` 零重训扩容——突变后信念覆写 `70.0%–70.2%` 碾压 Next-Token CE（`6.8%`）与 4 层 RoPE Full-KV Transformer（`0.0%`）；
  - [`v9-pure2cell-flow-duplex.md`](notes/v9-pure2cell-flow-duplex.md)：`StreamLM v9`（`91055f0`）无层 `1,120 B` `Pure-2-Cell` 全双工流式语言脑（`L1..L4` × `Arm A/B/C` × `N=80→4,096`）与三处精确物理瓶颈定位；
  - [`v10-calcium-eligibility-sparse-mup.md`](notes/v10-calcium-eligibility-sparse-mup.md)：`StreamLM v10`（`a4fa636`，`1,440 B`）突触前残余钙资格迹 + $\text{Mg}^{2+}$ 去极化门控 + $O(1)$ 神经发生稀疏缩放（`N=80→4,096` `252×` 扩容）与 `L4` 近因泄漏复核补记；
  - [`v11-decrutched-flow-trust.md`](notes/v11-decrutched-flow-trust.md)：`StreamLM v11`（`b28af81`，`1,984 B`）100% 零均值冷启动纯 SiLU + Frey & Morris `S1_ij` 两级行对齐位图（`N=4,096` CPU `9.7×–165×` 提速）与严格零泄漏 3 臂盲审；
  - [`v12-pv-homeostasis-sensory-scaling.md`](notes/v12-pv-homeostasis-sensory-scaling.md)：`StreamLM v12`（`0a82f38`，`1,984 B`）局部非负 `PV+` 胞体分流稳态彻底切除全局 `N_hid` 拐杖（`0` 次 `N_hid` 读取）、补全双耳 `[56..59]→皮层` 投射、主线 `Arm C × 3 籽` `1,020×` (`N=80→16,384`) 扩容与 `N=4,096` 冠军脑 `1,641.1 B/s` (`30.3×` vs `v10`, `3.11×` vs `v11`) 纯 CPU 吞吐；
  - [`v13-evolved-pv-2hop-rescue.md`](notes/v13-evolved-pv-2hop-rescue.md)：`StreamLM v13`（`df2a8fd`，`1,992 B`）演化型戴尔法则阿德里安全或无尖峰计数加性基尔霍夫 `PV+` 稳态（`pv_p[0..1]`，`0` 次 `N_hid` 读取、彻底消除低 `th` 饱和与 `0.90/12.5/0.02` 手工常数）、`L3 2-hop` 升至 `11.7%`（`2.25×` vs `v12`）、`L4` 零泄漏信任 `27.5%`（`5.9×` vs `v12`）、`N = 16,384` 将 `actH` 压至 `23.4`（较 `v11` 收紧 `3.26×`，全籽 `g_inh = 0.97..1.73` 零饱和），并暴露 `N >= 4,096` 米尔斯比脉冲幅值衰减；
  - [`v14-int8-allornone-multihop.md`](notes/v14-int8-allornone-multihop.md)：`StreamLM v14`（`f442767`，`1,992 B`）逆米尔斯比增益补偿突发率 `tanh((un-th_eff)*(1+g_inh))` + 原生 `int8_nearest` 突触（`Train-as-You-Fly` 退火 QAT `q_alpha: 0→1`）+ 萨瓦纳 1/2/3 跳食物链：`3/3` 籽 100% 存活，`L3` 三籽均值 `+104.3 ± 16.8`（`2-hop 25.4%`、`3-hop 26.2%`、`Repro 0.82`），`N = 4,096` `L1(K=48) +407.6`（`9.4×` vs `v13`、`actH = 11.6`）、`N = 16,384` 翻正至 `+134.4`（`actH = 19.0` 较 `v11` 收紧 `4.02×`、`w127 = 0.016%`）；
  - [`v16-coalesced-cuda-evolved-morphogenesis.md`](notes/v16-coalesced-cuda-evolved-morphogenesis.md)：`StreamLM v16`（`0e61c70`，`2,008 B`）`128`-线程二维合并 CUDA 内核（`0` spills、`0.536s` / `3.15M brain-ticks/s` 达 `v15` `17.5×`）+ 100% 自然演化表层/深层皮层形态发生（`dev_p[0..3]`，`0` 硬编码比例/`0.65`/`S2=1`）+ Attwell-Laughlin 可塑性标记代谢成本（`c_plast_atp = 0.004`）+ 机会成本大额奖池全额终端序列生态：`15/15` Gate-0（含永久 `Check 0b/0c/8b/12`）+ `6/6` `sm_120` 验真，`N = 4,096` `L1(K=48)` 均值 `+644.5`（`seed=101: +1,654.9`）、`N = 16,384` 均值 `+409.9`（`3.05×` vs `v14`，`seed=101: +1,299.6`, `actH = 17.5`, `deep = 49.9%`），`N = 4,096` 16 核 CPU `9,196.3 B/s`（`169.7×` vs `v10`），`100k`-字节全籽 `w127 < 0.18%` 零钙化，并精准隔离 4 处物理缺陷作为 `v17` 靶点；
  - [`v17-efference-gaba-compositional.md`](notes/v17-efference-gaba-compositional.md)：`StreamLM v17`（`3569fbc`，`2,008 B` / `seed=101` 自发加倍 `3,992 B`）运动传出副本 + 全幅 `[60..62]` 本体感觉 + 无冻结连续 `g_inh ∈ [-0.35, 8.0]` + `2×` 早指针巩固 + `Exam 6` 零样本双因子组合泛化：逆序晚接地 3 跳 `3hL` 翻倍至 **`23.5%` @ `N=4,096`（`seed=303: 45.5%`）、`16.7%` @ `N=16,384`**（对比 `v16` `0.0%`），`silent_flow_10t` `2hL=8.8%` 击败 `rushed_1t=4.9%`，同时诚实证伪 `[小脑 N=256 下 VIP 负电导下界 g_inh >= -0.35]` 与 `food_sum < 100` 硬悬崖；
  - [`v18-lamina-pv-selfstop-compositional.md`](notes/v18-lamina-pv-selfstop-compositional.md)：`StreamLM v18`（`09fa9a1`，`2,008 B`）严格戴尔法则表层/深层分池 `PV+`（`g_inh_surf, g_inh_deep ∈ [0, 8]`，冷启动 `N=4,096` 首证 `g_surf=0.168 > 0, g_deep=0.000, deepF>0`；`N=4,096` 16 核 CPU `10,243 B/s` 达 `v10` `189×`；`seed=101` `S1` 零重训自 `-0.06` 爬升至 `+420.0` @ `N=2,048`）与三项高价值 Duhem–Quine 负发现（`-0.60×` 胜后回扣抗赫布毒化 `S1`、`cc_sig=0.693` 放大回声、单侧 `g_inh >= 0` 在 `100k` 马拉松 `actH: 5.05→0.195` 熄火），联合 `IFT-6A/6B` 直指 `v19`；
  - [`v19-cortical-efference-tonic-vippv.md`](notes/v19-cortical-efference-tonic-vippv.md)：`StreamLM v19`（`ac9cb4c`，`2,008 B`）删除 `-0.60×` 胜后抗赫布回扣 + Phase-0 胜出 `M1` 皮层路由运动传出副本 + 紧张性 `VIP+/PV+`（`G_PV_TONIC=0.25, cort_gain>=1.0`）+ 无界 `cc_sig=0.36*softplus(d3)`：`seed=101` 迅速复苏（`S1 +201.47, Repro 0.98, L1/2=12.4%/3.7%`、`S2 -78.90, mut 12.2%`、`S4 trust 6.2%`、`Exam 5` `18` 次繁育 `w127=0.024%`、`Exam 6 L2` 原子回忆 `45.8%` @ `N=512`、`N=4,096` 16 核 CPU `10,926.4 B/s` = `201.6×` vs `v10`），并经三轮结构复盘导出“负 `PV+` 下界代数不变性定理”与 `brain.cur[OFF_PHON]` 绕过 `C_theta` 胞体根因；
  - [`v20-somatic-readout-spillover-diagnostic.md`](notes/v20-somatic-readout-spillover-diagnostic.md)：`StreamLM v20`（`2,008 B` 部分诊断止损里程碑）`15/15` Gate-0 + `6/6` `sm_120` 对齐验证无预筛 `N=256` Stage-A 屏幕彻底消除梯度尖峰（`P1 step 1 gn=0.17`），同时联合 Track B `IFT-7A` 在 `seed=101` 即刻捕获并证伪共享 `C_theta` 下 `(u[OFF_PHON] - x_ext) >= 0.32` 造成的 $\tau+1$ 教师钳位泄漏溢出（`(1-leak)*u_old ≈ 0.58 >= 0.32`, `IFT-7A prose_silence 84.5%→0.53%`, `v20 seed=101` 静音至 `-91.67 / actH=0.0`），促成 `v21` 洁净回退与永久 `Check 10c` 门禁。

## 快速只读命令（零第三方依赖）

```bash
python3 -IB wiki/tools/wiki.py focus          # 查看当前语言线焦点与灰色脚手架账本
python3 -IB wiki/tools/wiki.py stages         # 查看代谢语言损失原理与 L1->L4 / Arm A-B-C 规范
python3 -IB wiki/tools/wiki.py notes          # 列出所有版本实验卡及主线判断
python3 -IB wiki/tools/wiki.py notes v8-metabolic-text-survival
python3 -IB wiki/tools/wiki.py search elig    # 多关键词全文交集检索
python3 -IB wiki/tools/wiki.py check          # 校验单 H1、相对链接、SHA-256 指纹与路径卫生
```
