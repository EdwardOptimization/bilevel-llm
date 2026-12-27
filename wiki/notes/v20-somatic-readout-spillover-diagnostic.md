<!-- wiki-note {"id":"v20-somatic-readout-spillover-diagnostic","version":"StreamLM v20 (Diagnostic Stop-Loss)","tags":"StreamLM v20 胞体发声 教师钳位溢出 硬不变量止损 Duhem-Quine IFT-7A Check10c 无预筛N256 2008B","sources":[{"path":"streamlm_v20/results/streamlm_v20/lineage_v20_dend_armC_seed101.json","sha256":"c5e000fbc03c8bf9946f9b5b1ec803c596d83fc6d9ddfe856747db7a87b1b489"},{"path":"streamlm_v20/results/streamlm_v20/parity_v20_5080.json","sha256":"309b3482fd850eb25e100b94260c75dec2f2654c3eb79f912548e24f4054c4be"},{"path":"streamlm_v20/core/symbolic_ecology_v20.hpp","sha256":"02aed61e2dc2486455d4107b8c2f31508052badd613e49dac1a54e58b0af48fc"},{"path":"AGENTS.md","sha256":"6f45ff99671e86c3a7c486f3de5816a6eadc802ca494434e0126b96a255fe19f"},{"path":"PRIORS_LEDGER.md","sha256":"b956206822ea4d0288d18d52eb205531295462d0b20adb6a6fd2e9e9beac559a"}]} -->
# StreamLM v20（部分诊断止损）：共享 `C_theta` 胞体发声的 $\tau+1$ 教师钳位溢出硬不变量证伪

**结论**　**`StreamLM v20`（`2,008 B` at `H=16`、`0` 新增 DNA 浮点）通过全部 `15/15` Gate-0 与 `6/6` RTX 5080 `sm_120` 对齐（`0` spills、PyTorch↔CPU64 `dfit = 3.815e-06`、`GPU 1,060 ms/gen`），并完成 `Arm-C seed=101` 全流程；随后结合 Track B `IFT-7A`（`ift7a_4char_ablation.json`）与 `seed=101` 证据立即触发分叉止损（主动终止 `seed=202/303`，节省 25 分钟 RTX 5080 算力），确认两项决定性实验事实：**

1. **条件负发现（Duhem–Quine 硬不变量违例）**：
   - **`[Somatic (u[OFF_PHON] - x_ext) >= 0.32 readout under shared C_theta]` 在 `[x_in = 1.0 教师示教钳位]` 下必然失效**：
     * 在每个教师示教拍 $\tau$（`wid < 0`, `x_ext[OFF_PHON + a] = 1.0`），共享 `C_theta` 将运动神经元膜电位 `u[OFF_PHON + a]` 充至 `~+1.05`；
     * 紧接着在 $\tau+1$ 散文拍（`x_ext == 0`），膜漏余项 `(1 - leak) * u_old ≈ 0.58 >= speak_th (0.32)` 必然溢出，强迫生物体在散文中被动复读刚刚听到的教师动作字节（Track B `IFT-7A` 开启 `somatic_readout=true` 后 `prose_silence` 从 `84.5%` 断崖崩塌至 **`0.53%`**，即 `99.5%` 散文胡言！）；
     * 叠加 `drv / leak` 的静态膜偏置漂移，迫使 `Sep-CMA-ES` 在 `v20 seed=101` 中将整脑静音成 `-92` 静默石（`S1` 盲测 `-91.67, L1=2%, actH=0.4, prS=88.3%`，`S2..S4` 全静音 `-92.23 / -94.72 / -92.09, actH=0.0`）。
2. **正向验真——无预筛 `N=256` 纯 `N(0, 0.22)` Stage-A 受精卵筛查与严格戴尔法则分池 `PV+`**：
   - 恢复 `v16` 无预筛 `N=256` 屏幕（`24 × 20` BPTT 步、`0` `prs_scr>=0.85` 预筛、`0` `N=192→256` 跳变）彻底消除了 `v18`/`v19` 的 `P1 step 1` 梯度爆炸（`gn = 29.20 → 0.17`），`seed=101` Stage-A 顺利爬升至 `step 50 hit = 27.5%, E_all = +15.2`、`step 175 E_all = +27.8, food = 121..144`；
   - 严格戴尔法则分池 `PV+`（`G_PV_TONIC = 0.0`）在 `Check 10b` 验证 `N=4,096` 冷启动 `g_surf = +0.693 > 0, g_deep = 0.000 == 0`，`Check 4` `N=80→16,384` `RMS = [0.281..0.215]` 稳如磐石。

- **核验原件**：[`lineage_v20_dend_armC_seed101.json`](../../streamlm_v20/results/streamlm_v20/lineage_v20_dend_armC_seed101.json) · [`parity_v20_5080.json`](../../streamlm_v20/results/streamlm_v20/parity_v20_5080.json) · [`symbolic_ecology_v20.hpp`](../../streamlm_v20/core/symbolic_ecology_v20.hpp) · [`AGENTS.md`](../../AGENTS.md) · [`PRIORS_LEDGER.md`](../../PRIORS_LEDGER.md)

**主线判断**　部分诊断止损里程碑 · 精准捕获并固化“教师钳位零溢出不变量”（下版升级为永久 `Check 10c`），同时验真无预筛 `N=256` Stage-A 屏幕与严格戴尔法则分池 `PV+`；立即在 **`StreamLM v21`** 执行单点回退（无状态 `cur[OFF_PHON]`）与四项已验真升级的洁净合流。
