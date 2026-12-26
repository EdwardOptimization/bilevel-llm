<!-- wiki-note {"id":"v8-metabolic-text-survival","version":"v8 (43e8fa1)","tags":"v8 稳态代谢 做功导出 付费繁育 Next-Token-CE Full-KV-Transformer 突变覆写 64x扩容","sources":[{"path":"results/metabolic_text_survival_v8.json","sha256":"885714806f521e4193eaecfc3fc13c8d505bb023e9db3b5790d99b458e9b529d"}]} -->
# Bilevel-LM v8（43e8fa1）：达尔文稳态代谢文本生存与 64× 零重训扩容碾压 Next-Token CE 及 KV Transformer

**结论**　**将外层目标从交叉熵彻底更换为具身第一性原理的“稳态代谢上限 + 导出做功”（`cum_net_energy + 25.0 * repro_count + 0.005 * ticks_alive`，零交叉熵、零内部偷看、能量守恒误差 `<1e-9`、完备 `64×` $\mu$P 比值 `0.77×–1.16×`）：仅在 `D=64` 选育的 `3.99 KB` DNA 零重训放大至 `D=4,096`，在 `K=128, T=16,384` 未见 `wiki_test` 高负载流上适应度由 `-112.6` 跃升至 `+727.3 ± 163.0`（峰值 `D=1,024` `+926.4`）、繁育 `0.0 → 4.5` 胎、已知准确率 `12.5% → 82.9%`（首遇即达 `97.8%`）、突变后旧信念覆写率 `0.0% → 70.2%`、未知与散文静默 `98.7% / 100.0%`、脑能耗节省 `73.3%`；同场正面击败 Next-Token CE 训练规则（适应度高 `4–5×`，突变后覆写率 `70.0% vs 6.8%` 提升 `10.3×`）以及 `725K` 参数 4 层 RoPE Full-KV Transformer（`-61.15 / -91.61`，突变后覆写 `0.0%`）与 `TTT-Linear / Gated DeltaNet`。**

- **核验原件**：[`metabolic_text_survival_v8.json`](../../results/metabolic_text_survival_v8.json)
- **诚实边界**：`v8` 仍保留人为划定的 `[256, D, D//2]` 层级外壳与独立输出细胞 $G_\omega$，尚未实现无层自生长与多跳心流/多主体分辨，直接导出 `StreamLM v9`。

**主线判断**　已归档里程碑 · 实锤“稳态代谢 + 付费繁育做功”目标函数在非平稳信念覆写上对 Next-Token CE（10.3×）与 KV Transformer 的代差优势；转向无层 Pure-2-Cell 全双工 StreamLM v9。
