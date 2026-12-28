<!-- wiki-note {"id":"starship-ift11-firstshot-edgeswap-echo-schooling","version":"Starship IFT-11","tags":"Starship IFT-11 Single-Individual Cognitive Baseline First-Shot Zero-Feedback Critical-Edge Swap D Pure-Cochlea allow_listening_motor_clamp=0 Channel-Conflict Vocal Babbling 1:1 Echo Schooling Closed-Loop Active Inquiry Open-Loop Yoked Replay StreamLM v16 v22","sources":[{"path":"ift11_living_brain/results/summary_ift11_flight_test.json","sha256":"8edb0da16fbdcb7d04a5342eb9678578f2ed24be2427392001ea78eba66a4bf4"},{"path":"ift11_living_brain/REPORT_IFT11.md","sha256":"1d20e16cc1b18a3e9c9ece8906cf18f7c3cac6c53681ef96869fa556bbf8d50d"},{"path":"PRIORS_LEDGER.md","sha256":"10c2720695c5a390a990f75487ac68dd1af212e7ac8078508fe3c181484852f4"}]} -->
# Starship IFT-11：单个体三大去捷径认知基线审计（首次零反馈关键边互换、纯耳蜗牙牙学语与 1:1 跟读、闭环主动探查）

**结论**　在严格 **CPU + NVMe（8 线程 `nice -n 10`）、0 DNA 演化/改写、0 C++ 核心物理改动（`core_branch_delta: 0, core_float_delta: 0`）、单池严格非负 `g_inh >= 0`** 与 `bitter_lesson_gate.py` 三重门禁下，`Starship IFT-11` 对全部 **3 个无筛选种子（`101, 202, 303`, `ddof = 1`）** 的 `StreamLM v16`（$K=1$，`2,008 B`）与 `StreamLM v22`（$K=4$，`2,584 B`）锁定了三大单个体认知能力无作弊基线（服务于 `StreamLM v24` 演化目标）：

1. **Gate-0 与三道门禁全绿（`3/3`）**：[`PROPOSAL.json`](../../ift11_living_brain/PROPOSAL.json) 通过 `bitter_lesson_gate.py --mode pre-launch`（`ok: true`, `15/15` 冻结 DNA SHA-256 核验通过，`0` 拐杖/`0` 隐私泄漏）；官方 `streamlm_v16`/`v22` 达成 **`8/8` `0.000e+00`** 位级对齐；程序级不变量验证 `exam_max|blood_dE| = 0.0e+00`、`exam_max_queries_per_entity = 1`、`max_abs_listen_motor_clamp = 0.0e+00`。
2. **`IFT-11A`（严格首次零反馈多跳 & 成对关键边互换 `D`，`M = 8` & `M = 96` 字符完全不重叠键，`4k -> 65k`）—— `NOT_PROVEN`**：
   - 在全部 `48` 个格点（`2hF/2hL/3hF/3hL`）上，未修改 `v16`/`v22` 的首次零反馈多跳准确率与无指针基线 `W_mask` 完全重合（`M=8` `65k` `v22`: `1st = 4.17–13.54%` vs. `W_mask = 7.29–12.50%`；`M=96` `65k` `v22`: `1st = 6.25–8.33%` vs. `W_mask = 4.17–7.29%`），方向边互换对比度 $\Delta_{\text{swap}}$ 全部在零附近震荡（`-6.25 ~ +6.25 pp`），联合翻转率 $D_{\text{joint}} \le 4.17\%$；
   - 与此同时，4 次带奖试错对照 **`W_RL4`** 在 `M=8` `2hL/3hL` 将 `v22` 从 `q1 = 6.2–12.5%` 推升至 **`q4 = 18.8–22.9%`**，直接证明此前 Stage 3 多跳分数主要来自多次试错 RL 而非首次关系传播。
3. **`IFT-11B`（纯耳蜗 `allow_listening_motor_clamp = 0` + 声道冲突 + 随机发声置换 $\pi \in S_M$ 牙牙学语与 1:1 跟读）—— 确证镜像钳位依赖 & 纯耳蜗 `NOT_PROVEN`**：
   - **Arm 0 声道冲突（`cochlea = c_A`, `motor_clamp = c_B != c_A`）**：全部 4 个模型（`v16_s1/s4`, `v22_s1/s3`）高度依赖外部发声口钳位（`M=96 16k`：`v22_s1 = 100.0%`、`v22_s3 = 87.5%`、`v16_s1 = 66.7%`、`v16_s4 = 50.0%` 跟随钳位，仅 `0.0–4.2%` 跟随耳蜗）；
   - **Arm 1 纯耳蜗被动听课（`allow_clamp = 0`）**：全部 `24/24` 格点严格 **`0.0%`**；
   - **Arm 2 纯耳蜗牙牙学语托儿所（$\pi \in S_M$）+ 1:1 跟读**：`v16_s1/s4` 与 `v22_s1` 全程 **`0.0%` 失声**；唯独 **`v22_s3`** 凭借演化出的胚胎投射自发牙牙学语（`babble = 11.1–29.1%`，`M=8 65k` 托儿所模仿 `2.1% -> 6.9%`、延迟召回 `12.5 ± 7.2%`、`M=96 65k` 延迟召回 `4.2 ± 4.2%`），在冷盘纯耳蜗 CLI 演示（[`talk_to_brain_v11.py`](../../ift11_living_brain/talk_to_brain_v11.py), `max_clamp = 0.0e+00`）单籽命中 `3/8`（`37.5%`），但无筛选三籽均值仍处于盲猜界内（`NOT_PROVEN`）。
4. **`IFT-11C`（单个体闭环主动探查 $a_t \to o_{t+1}$ 对阵开环轭合回放 `Open-Loop Yoked`，严格 `R_step1 = 0`）—— 清晰的二分结论**：
   - **工具接地两步执行（`grounded_tool`）—— `CONFIRMED` 且随脑容单调放大**：`v22`（$K=4$）在 `M=8` 从 `40.2% (4k) -> 44.0% (16k) -> 47.1 ± 4.8% (65k)`（超 Yoked **`+36.46 ± 2.71 pp`**，条件收获 `71.0%`），在 `M=96` 从 `33.3% (4k) -> 36.7% (16k) -> 49.0 ± 15.9% (65k)`（超 Yoked **`+36.04 ± 13.71 pp`**，`47.1×` 盲猜）；
   - **无提示自主试探发现（`uncued_discovery`, `0` 工具示范）—— `NOT_PROVEN`**：`10/12` 格点为 `0.0%`（仅 `v22 @ 65k` `M=8` 出现 `2.3%` 火花，相对 Yoked `-5.2 ~ -10.6 pp`），与 `IFT-11B` 同源暴露缺乏内源试探牙牙学语驱动。

- **核验原件**：[`summary_ift11_flight_test.json`](../../ift11_living_brain/results/summary_ift11_flight_test.json) · [`REPORT_IFT11.md`](../../ift11_living_brain/REPORT_IFT11.md) · [`fig_ift11_firstshot_echo.png`](../../ift11_living_brain/results/fig_ift11_firstshot_echo.png) · [`PRIORS_LEDGER.md`](../../PRIORS_LEDGER.md)

**主线判断**　已完成实飞归档 · 为 `StreamLM v24` 锁定了三道不可作弊的进化靶心：（1）单次零反馈关键边互换 $\Delta_{\text{swap}} >> 0$；（2）`allow_listening_motor_clamp = 0` 纯耳蜗自发牙牙学语与 1:1 跟读去钳位；（3）无提示闭环自主探查信用分配。
