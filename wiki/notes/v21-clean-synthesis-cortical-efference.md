<!-- wiki-note {"id":"v21-clean-synthesis-cortical-efference","version":"StreamLM v21","tags":"StreamLM v21 洁净四合一综合 M1皮层路由 严格戴尔法则分池PV Check10c零溢出 16384扩容 100k马拉松 2008B Exam6","sources":[{"path":"streamlm_v21/results/streamlm_v21/summary_streamlm_v21.json","sha256":"6a116c5ea6b9260ed4075dc1e020b9866a714d29c695e572397bae86b19c20cc"},{"path":"streamlm_v21/results/streamlm_v21/parity_v21_5080.json","sha256":"deb8b4bed9c4c30029c3df195d22404dd3fa929e14dff5399785809951f0502b"},{"path":"streamlm_v21/core/streamlm_v21.hpp","sha256":"210ee7e71e3ddbcc4877114b4af6de4fd0b3902ab7ed0638612347c99ee2a004"},{"path":"AGENTS.md","sha256":"6f45ff99671e86c3a7c486f3de5816a6eadc802ca494434e0126b96a255fe19f"},{"path":"PRIORS_LEDGER.md","sha256":"8684b7f3bfdb722f3dedc9e2c45754415b0fb66f5105af7b3ce19a2098ea105d"}]} -->
# StreamLM v21：洁净四合一综合（`M1` 传出副本 + 严格戴尔法则分池 `PV+` + 永久 `Check 10c`）全面复苏

**结论**　**`StreamLM v21`（`2,008 B` at `H=16`、`0` 新增 DNA 浮点、`0` 次 `N_hid` 读取）通过全部 `16/16` Gate-0（含新增永久 `Check 10c` 教师钳位零溢出不变量：`W_motor==0 -> 0%` 溢出、`v16_s101 prose_silence=96.9%`）与 `6/6` RTX 5080 `sm_120` 验真（`0` spills、全 6 夹具 `med = 0.00e+00`、PyTorch↔CPU64 `dfit = 1.907e-06`、`GPU 1,151.2 ms/gen`），并完成探索期主线 `Arm C × 3 籽 (101, 202, 303)` 16 核 FP64 盲审（`runtime_heap_allocs = 0`、`max_energy_balance_err = 8.868e-12`、`N=4,096` 16 核纯 CPU 吞吐 `8,810.2 B/s` = `162.5×` vs `v10`, `skipP = 99.991%`）。将四项独立验真的改进洁净合流且严格回退至无状态 `cur[OFF_PHON]` 后，系统全线强劲复苏：**

1. **`2/3` 籽（`101, 202`）横跨 `S1..S3` 全面繁育与多跳复苏（对比 `v18 0/3`、`v19 1/3`、`v20 0/1`）**：
   - **`L1` 盲测（`2,008 B`）**：`seed=101` 斩获 **`+236.95`（`dL_phi +329.32, Repro 1.11, L1/2/3 = 18.9%/4.3%/1.07% [L=3 达 5.4× 随机], prS 95.7%`）**，`seed=202` 斩获 **`+245.86`（`dL_phi +338.26, Repro 1.12, L1/2/3 = 20.6%/3.2%/0.41%, prS 96.1%`）**，`seed=303` `-93.90`（三籽不过滤均值 **`+129.64`, `Repro = 0.74`**）；
   - **`L2` 盲测**：`seed=101` `-84.80`（`mut = 12.7%, L1/2 = 11.8%/3.7%, Repro = 0.02`），`seed=202` `-84.73`（`mut = 12.8%, L1/2 = 16.1%/0.5%`）；
   - **`L3` 盲测（去稀释 `1/2/3-hop` 正向+晚接地）**：`seed=101` 达 **`-12.05`（`dL_phi +82.84, Repro 0.34, 1h = 42.3%, 2hF/L = 21.5%/11.1%, 3hF/L = 18.0%/11.7%`）**，`seed=202` 达 **`-33.96`（`dL_phi +60.98, Repro 0.25, 1h = 45.7%, 2hF/L = 25.7%/18.7% [晚接地 2 跳达 1.5× 随机], 3hF/L = 23.3%/9.0%, actH = 15.5, gInh = 0.43`）**；等周期消融中 `silent_flow_10t 3hL = 11.3%` 击败 `rushed_1t = 10.0%`；
   - **`L4` 零泄漏主体分辨**：`seed=202` 达成 `contested trust = 10.3%`（`liar_trap = 4.4%`, `2.3×` 真伪比）与未见说话人 `Charlie = 10.7%`（`0.0%` 骗子陷阱）。
2. **`1,020×` 零重训扩容（`N = 80 → 16,384`）直接证真“严格戴尔法则 `G_PV_TONIC = 0.0` 对称性”**：
   - 三籽不过滤 `L1(K=48)` 适应度由 `N=80: -42.8 → N=128: +24.8 → N=192: +164.8 → N=256: +262.9 → N=512: +471.0 → N=1,024: +480.9 → N=2,048: +524.2 → N=4,096: +312.7`（**较 `v19` `+7.8` 暴涨 `40×`！**）→ **`N=16,384: +148.6`**（即便含一颗静音籽仍超越 `v14` 的 `+134.4`！）；其中 `seed=202` 飙至 **`+998.5 @ 2k / +867.6 @ 4k / +394.8 @ 16k`**，`seed=101` 达 **`+668.5 @ 2k / +145.0 @ 16k`**，`actH` 严格受控于 `0.73 → 13.91`（`gInh = 0.00 → 0.28`, `deep = 53.8%`）；
   - `L3` 扩容在 `N=128` 翻正至三籽均值 **`+5.3`**（`seed=101: +139.7`, `2hF/L = 21.0%/8.6%, 3hL = 6.7%`）。
3. **`Exam 5` `100,000`-字节非衰老马拉松（`N=1,024`, 20 章 × 5k B）双籽稳跑无钙化**：
   - `seed=101`：`3,456 B/s`，`CurAcc: 23.9% → 16.7%`，`actH: 9.8 → 2.8`，**`w127 = 0.030%`, `s2_127 = 0.032%`, `21` 次繁育**；
   - `seed=202`：`3,661 B/s`，`CurAcc: 28.9% → 11.6%`，`actH: 8.2 → 4.2`，**`w127 = 0.337%`, `s2_127 = 1.784%`, `40` 次繁育**。
4. **诚实前沿与负现象记录**：
   - `Exam 6` 零样本组合扩容中原子回忆表现强劲（`L2` `seed=101` `50.3% @ 256`、`seed=202` `48.6% @ 1k / 48.4% @ 16k`；`L3` 原子三籽不过滤达 **`55.6% @ 4k`** [`66.7%/100.0%/0.0%`]），但零样本未见组合 **`comp_zeroshot` 仍为 `0.00%`**；
   - `seed=303` 在 `P1 step 1`（屏幕 `T=90` 切换至 `P1 T=110`）发生 `gn=29.83` 梯度尖峰后静音（`actH=0.61`），提示下版应统一屏幕与 `P1` 轨迹长度 `T` 以冲击 `3/3` 全活。

- **核验原件**：[`summary_streamlm_v21.json`](../../streamlm_v21/results/streamlm_v21/summary_streamlm_v21.json) · [`parity_v21_5080.json`](../../streamlm_v21/results/streamlm_v21/parity_v21_5080.json) · [`fig_streamlm_v21_overview.png`](../../streamlm_v21/results/streamlm_v21/fig_streamlm_v21_overview.png) · [`streamlm_v21.hpp`](../../streamlm_v21/core/streamlm_v21.hpp) · [`AGENTS.md`](../../AGENTS.md) · [`PRIORS_LEDGER.md`](../../PRIORS_LEDGER.md)

**主线判断**　已完结归档健康综合里程碑 · 彻底清除 `v17`–`v20` 全部回归，以 `16/16` 永久门禁（含 `Check 10c`）和 `2/3` 全阶段复苏 + `N=4,096` `40×` 跃升 + `100k` 马拉松双籽 `21/40` 繁育建立新洁净基线；下一代直指 `3/3` 屏幕长度对齐与零溢出双槽组合竞争排队。
