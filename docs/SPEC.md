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
| `reading_key` | `str` | 采集帧唯一主键（用于确定性排序） |
| `bench_id` | `str` | 注浆台架编号 |
| `mold_slot` | `str` | 模具工位号（空槽标记 `EMPTY`） |
| `epoch_sec` | `int` | 采样秒级时间戳 |
| `specific_gravity` | `float` | 泥浆比重（g/cm3） |
| `thixotropy_idx` | `float` | 触变性指标 |
| `injection_bar` | `float` | 注浆压差（bar） |
| `absorption_rate` | `float` | 实测吃浆速率（mm/min^0.5） |
| `slot_empty` | `bool` | 是否为空模填充槽位 |
| `batch_lot` | `str` | 所属泥浆注浆批次分片 |

### 1.3 `MoldAggregateReport` (`mold_combine.contracts`)

包含 `profile_id`、`batch_lots`、`valid_rows`、`weight_total`、`feat_means`、`feat_variances`、`rate_mean`、`rate_variance`、`grad_coeffs`、`grad_offset` 与 `weighted_mse`，内部附带可结合的 `ScaledMomentBlock` 供跨微批无损合并。

## 2. SQLite WAL 表设计 (`kiln_checkpoint`)

- `cast_calibration_vers`：保存标定版本配置、当前激活标志与 `rev_seq` 乐观锁字段。
- `cast_ckpt_snapshots`：保存按递增序号排列的模型系数、截距、衰减步数、已见样本数与提交/撤回状态。
- `cast_receipt_log`：记录提交键、载荷摘要与检查点指针，保证重复提交幂等。
- `cast_isolated_molds`：记录因微裂泄压被隔离或降权的工位与残差评分。
- `cast_event_journal`：记录版本切换、检查点推进与撤回回滚的审计事件。

## 3. HTTP 接口规范

- `GET /healthz` -> `200 {"healthy": true, "profile_id": "...", "rev_seq": N, "snapshot_id": "..."}`
- `GET /routes` -> `200 {"endpoints": [...]}`
- `GET /api/calibration` -> `200 {CalibrationProfile JSON}`
- `GET /api/molds/isolated` -> `200 {"total": N, "molds": [...]}`
- `POST /api/cast/submit` -> 提交 `submit_id`, `cutoff_start`, `cutoff_end`, `readings`；返回合并统计、衰减更新参数与快照 ID。
- `POST /api/cast/audit` -> 提交 `cutoff_start`, `cutoff_end`, `readings`；返回五态等价误差与吃浆速率对账结果。
- `POST /api/cast/rollback` -> 提交 `batch_lot`, `reason`；撤回异常分片并返回回滚后检查点。
