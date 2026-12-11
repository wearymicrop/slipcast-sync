# `slipcast_sync` 数据契约与接口规范

## 1. 核心数据契约

### 1.1 `CalibrationProfile` (`kiln_checkpoint.contracts`)

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `profile_id` | `str` | 标定版本标识（如 `cal-2026-r1`） |
| `rev_seq` | `int` | 乐观锁单调修订序号 |
| `gravity_base` | `float` | 泥浆比重参考中心（g/cm3） |
| `thixotropy_base` | `float` | 泥浆触变指数参考中心 |
| `pressure_base` | `float` | 高压注浆压差参考中心（bar） |
| `channel_spans` | `tuple[float, float, float]` | 三个工艺通道的标准缩放跨度 |
| `span_floor` | `float` | 零方差保护阈值 |
| `step_eta` | `float` | 基础梯度学习步长 |
| `decay_beta` | `float` | 随累计步数衰减的系数（0 < beta <= 1） |
| `clip_radius` | `float` | 梯度范数裁剪上限 |
| `crack_residual_cap` | `float` | 模腔微裂残差告警门限 |
| `thick_wall_bar_min` | `float` | 厚壁高压合法工况最低压力阈值（bar） |

### 1.2 `StationReading` (`slurry_intake.contracts`)

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `reading_key` | `str` | 台架内采集帧主键（自然键的一部分，跨台架可同号） |
| `bench_id` | `str` | 注浆台架编号（自然键的一部分） |
| `mold_slot` | `str` | 模具工位号（空槽标记 `EMPTY`） |
| `epoch_sec` | `int` | 采样秒级时间戳 |
| `specific_gravity` | `float \| null` | 泥浆比重（g/cm3），`null` 表示该通道缺测 |
| `thixotropy_idx` | `float \| null` | 触变性指标，`null` 缺测 |
| `injection_bar` | `float \| null` | 注浆压差（bar），`null` 缺测 |
| `absorption_rate` | `float \| null` | 实测吃浆速率（监督标签），`null` 缺测 |
| `slot_empty` | `bool` | 是否为空模填充槽位 |
| `batch_lot` | `str` | 所属泥浆注浆批次分片 |
| `missing_channels` | `tuple[str, ...]` | 解析得到的缺测通道名（只读派生字段） |

> 读数自然键为 `(profile_id, bench_id, reading_key)`：不同台架的同号读数互为独立身份、全部计入；同台架同键的复测按版本化账本处理（见 §2）。NaN/Inf 与哨兵值仍走整行 `FAULT` 剔除路径；显式 `null` 才进入单通道缺测裁决。

### 1.3 `MoldAggregateReport` (`mold_combine.contracts`)

包含 `profile_id`、`batch_lots`、`valid_rows`、`weight_total`、`feat_means`、`feat_variances`、`rate_mean`、`rate_variance`、`grad_coeffs`、`grad_offset` 与 `weighted_mse`，内部附带可结合的 `ScaledMomentBlock` 供跨微批无损合并。

## 2. SQLite WAL 表设计 (`kiln_checkpoint`)

- `cast_calibration_vers`：保存标定版本配置、当前激活标志与 `rev_seq` 乐观锁字段。
- `cast_ckpt_snapshots`：保存按递增序号排列的模型系数、截距、衰减步数、已见样本数与提交/撤回/取代状态（`ACTIVE` / `ROLLED_BACK` / `SUPERSEDED`）。
- `cast_receipt_log`：记录提交键、载荷摘要与检查点指针，保证重复提交幂等。
- `cast_isolated_molds`：记录因微裂泄压被隔离或降权的工位与残差评分。
- `cast_event_journal`：记录版本切换、检查点推进、读数账本变更、缺测挂起/补齐与撤回回滚的审计事件。
- `cast_reading_ledger`：读数版本化账本，自然键 `(profile_id, bench_id, reading_key)` 上仅允许一条 `ACTIVE`（部分唯一索引），旧版本置 `SUPERSEDED`；字节级重传标记 `DUPLICATE` 且不改变状态。
- `cast_submission_index`：每个提交的规范载荷、缺口裁决与单调 `seq`，是断电续跑与复测后确定性尾部重建的重放来源。
- `cast_channel_stats`：按 `(profile_id, bench_id, mold_slot, channel)` 维护 Welford 在线均值/二阶矩，并物化台架级 `('*')` 回滚行，作为缺测插补的证据库。
- `cast_pending_gaps`：被裁决为 `HOLD_RETEST` 的读数及其缺测通道、规则码与原始载荷，补测到达后状态置 `RESOLVED`。

### 2.1 并发、复测与原子性语义

- 单个 SQLite 连接由进程内可重入锁串行化，配合 `busy_timeout` 与 WAL：多台架并发提交不再因快照头移动返回 409，而是按锁顺序依次原子落账。
- 一次提交的账本注册、缺口挂起、通道统计、提交索引、快照与回执在**同一事务**内发布；进程崩溃时整笔回滚，重连后状态与崩溃前一致。
- 同台架复测：旧账本版本 `SUPERSEDED`，作废包含该身份的最早提交及其后继快照尾部，再以锚点快照（pivot 的前一快照）为起点、按原始 `seq` 顺序重放；修正提交以合并后的完整 pivot 载荷占位，保证行数不增不减、衰减步数与同边界微批重放严格一致。

### 2.2 单通道缺测裁决规则 (`slurry_intake.gap_policy`)

| 规则 | 触发条件 | 动作 | 依据字段 |
| --- | --- | --- | --- |
| `GAP-R1-LABEL` | `absorption_rate` 缺失 | `HOLD_RETEST` | 监督标签缺失无法产生梯度 |
| `GAP-R2-MULTI` | ≥2 个特征通道缺失 | `HOLD_RETEST` | 插补将主导特征向量 |
| `GAP-R3-HISTORY` | 同台架同槽/台架级历史样本不足或 CV 超阈 | `HOLD_RETEST` | `min_history_samples=8`、`max_history_cv=0.25` |
| `GAP-R4-IMPUTE` | 同台架存在足够且稳定的历史 | `IMPUTE` 并按不确定度降权 | 历史 `count`、`mean`、`cv`、回退层级、`weight_factor` |

仅采信同台架证据（精确槽位 → 台架级回滚，后者要求翻倍样本量并附加惩罚），冷台架不会借用其他台架的工艺特征。每条裁决随提交响应返回并在 `cast_submission_index` 留痕。

## 3. HTTP 接口规范

- `GET /healthz` -> `200 {"healthy": true, "profile_id": "...", "rev_seq": N, "snapshot_id": "..."}`
- `GET /routes` -> `200 {"endpoints": [...]}`
- `GET /api/calibration` -> `200 {CalibrationProfile JSON}`
- `GET /api/molds/isolated` -> `200 {"total": N, "molds": [...]}`
- `GET /api/cast/gaps` -> `200 {"total": N, "profile_id": "...", "gaps": [...]}`，列出待补测缺口及其规则码。
- `GET /api/cast/ledger` -> `200 {"total": N, "entries": [...]}`，查询读数账本版本与 `ACTIVE/SUPERSEDED` 状态。
- `POST /api/cast/submit` -> 提交 `submit_id`, `cutoff_start`, `cutoff_end`, `readings`（数值通道允许 `null`）；返回合并统计、衰减更新参数、快照 ID、`gap_decisions` 与 `ledger` 计数。
- `POST /api/cast/retest` -> 提交 `bench_id`, `reading_key`, `cutoff_start`, `cutoff_end`, `reading`；将补测样本走标准提交路径并关闭对应挂起缺口，返回 `gap_resolved: true`。
- `POST /api/cast/audit` -> 提交 `cutoff_start`, `cutoff_end`, `readings`；返回五态等价误差与吃浆速率对账结果。
- `POST /api/cast/rollback` -> 提交 `batch_lot`, `reason`；撤回异常分片并返回回滚后检查点。
