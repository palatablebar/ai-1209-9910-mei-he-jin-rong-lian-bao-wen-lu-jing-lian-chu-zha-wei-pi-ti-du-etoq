# 接口与数据规格说明书 (`SPEC.md`)

## 1. 核心数据契约

### 1.1 坩埚出镁取样 (`CrucibleTapRecord`)

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `tap_id` | `str` | 全局唯一出镁取样编号 |
| `hearth_id` | `str` | 保温炉膛编号（如 `H01`–`H04`） |
| `sample_ts_ms` | `int` | 采样时间戳（毫秒） |
| `flux_ratio_ppm` | `float` | 精炼剂投料比例读数（可能含高基线偏移） |
| `oxide_ppm` | `float` | 氧化夹杂含量（ppm） |
| `bath_temp_c` | `float` | 熔体基准温度（可能含高基线热值偏移） |
| `target_dross_delta` | `float` | 实测除渣残余偏差目标值 |
| `is_purge_pad` | `bool` | 是否为清炉/空坩埚/填充占空记录 |
| `alloy_grade` | `str` | 镁合金牌号（默认 `AZ91D`，用于二期多牌号打包扩展） |

### 1.2 精炼规则代际 (`SmeltEpochRule`)

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `epoch_version` | `int` | 单调递增规则代际号（起始为 1） |
| `flux_clip_norm` | `float` | 精炼剂梯度 L2 范数限幅上限 |
| `oxide_alert_ceiling` | `float` | 氧化夹杂突增隔离阈值（ppm） |
| `decay_factor` | `float` | 历史微批梯度衰减系数 `[0.0, 1.0]` |
| `step_rate` | `float` | 精炼剂配比参数更新步长 |
| `weight_temp` | `float` | 风险分归一温度缩放因子（`> 0`） |
| `status` | `str` | 状态：`ACTIVE` / `SUPERSEDED` / `ROLLED_BACK` |

## 2. 关键业务不变量

1. **因果水位线不变量**：任何 `sample_ts_ms > watermark_ms` 的记录必须进入 `future_quarantined`，严禁参与当期缩放、权重、炉膛归约与梯度步进。
2. **掩码零贡献不变量**：`is_purge_pad=True` 或任一核心数值为 `NaN` / `Inf` 的记录必须被标记为掩码记录，添加任意数量掩码记录不得改变有效样本数、标准化输出、炉膛归约摘要或梯度向量。
3. **五态等价不变量**：同一有效样本集在（a）逐条流式、（b）微批、（c）全量合批、（d）乱序排列、（e）按炉膛分片并行归约五种路径下，最终梯度向量与统计摘要的逐元素最大绝对差必须 `< 1e-12`。
4. **高精度可逆撤回不变量**：对已合并分片执行撤回后，剩余炉膛聚合状态与从未合入该分片的状态差值必须 `< 1e-12`；对同一分片重复撤回保持幂等。
5. **换版与回滚隔离不变量**：当 `epoch_version` 切换或执行回滚时，梯度累积器自动隔离旧代际状态并清零旧累积量，同时拒绝将旧代际分片混入新代际归约。
6. **幂等提交与乐观锁不变量**：相同 `commit_key` 重复提交必须返回首次提交快照而不重复更新状态；规则更新或回滚若 `expected_version` 与库内当前版本不符，必须抛出版本冲突异常。
7. **分批-整批配比不变量**：同一有效样本集无论以逐条、微批、合批、乱序还是多炉膛分片上报，炉膛充分统计量只累加**原始加权通道矩**，标准化统一在汇总阶段按全局矩心执行；最终归约摘要、梯度与投料建议必须逐元素一致（最大绝对差 `< 1e-12`），与熔剂读数基线高低无关。
8. **全局取样幂等不变量**：同一 `epoch_version` 下相同 `tap_id` 即使出现在不同 `commit_key`（重试、重报、重启续报）中也只能被计一次；重复部分进入 `duplicate_tap_dropped` 计数，不得改变炉膛归约、梯度或投料建议。去重台账持久化于 `tap_ledger`，跨进程重启仍然生效。
9. **重启续报确定性不变量**：进程重启后协调器必须按 `tap_journal` 提交流水顺序重放，重建的炉膛累加器、全局缩放矩心、梯度状态与摘要 digest 必须与停机前逐值一致；续报后的最终状态与从未中断的连续上报一致。
10. **投料建议门控不变量**：建议门控仅基于已接收的有效样本计数；清炉占位、超水位线读数、非有限值一律不参与覆盖率与配比。门控输出 `READY` / `PROVISIONAL` / `WAITING` 三态及显式 `rationale` 与 `advice_basis`；`WAITING` 时配比保持基准值不变，`PROVISIONAL` 仅在取样时限到期且至少有一条有效样本时给出并标注降置信依据。

## 2.1 投料建议门控策略 (`DosingAdvicePolicy`)

| 字段 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `expected_hearths` | `("H01".."H04")` | 本炉次应到齐的保温炉膛集合 |
| `min_samples_per_hearth` | `2` | 单炉膛进入 READY 所需最少有效样本数 |
| `min_coverage_ratio` | `0.75` | READY 所需炉膛覆盖率 |
| `deadline_ms` | `None` | 取样时限；到期后仍未齐套则允许 PROVISIONAL 以免耽误除渣 |
| `provisional_min_samples` | `1` | 允许给出 PROVISIONAL 的最低有效样本数 |

裁决规则：

- **READY**：覆盖率达标且所有已覆盖炉膛满足配额，置信度 1.0，按 `base - step_rate * clip(全局梯度)` 给出集合级配比。
- **PROVISIONAL**：未达 READY 条件但 `now_ms >= deadline_ms` 且有效样本数不少于 `provisional_min_samples`；置信度 `0.5 * 覆盖率`，并在 `rationale` 中列明缺失炉膛与欠配额炉膛。
- **WAITING**：其余情况；配比保持基准配比不变，`rationale` 说明仍在等待的炉膛与配额。

集合级配比以代际固定基准 `DEFAULT_FLUX_WEIGHTS` 为起点，只依赖当前有效样本集合的全局梯度，与分批方式、流式步进轨迹无关，因此分批乱序收齐后的建议与整批上报完全一致。

## 3. HTTP API 规范

### `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "magnesium_flux_accum",
  "active_epoch": 1
}
```

### `GET /routes`
返回 `200 OK`，包含所有已注册方法与路径列表。

### `POST /api/v1/smelting/taps`
请求体：
```json
{
  "commit_key": "batch-2026-001",
  "watermark_ms": 1700005000000,
  "records": [
    {
      "tap_id": "T-001",
      "hearth_id": "H01",
      "sample_ts_ms": 1700004000000,
      "flux_ratio_ppm": 100000000.25,
      "oxide_ppm": 18.5,
      "bath_temp_c": 685.2,
      "target_dross_delta": -0.42,
      "is_purge_pad": false
    }
  ]
}
```
返回 `200 OK`，包含 `idempotent_replay`、`epoch_version`、`active_count`、`masked_count`、`future_quarantined_count`、`duplicate_tap_dropped`、`duplicate_tap_ids`、`isolated_hearths`、`grad_vector`、`flux_weights`、`dosing_advice`、`digest`。其中 `duplicate_tap_dropped` 统计跨批次/跨重启命中 `tap_ledger` 台账而被拒绝的重复取样数；`dosing_advice` 为本次提交后的建议门控快照（含状态、配比建议与依据）。

### `GET /api/v1/smelting/advice`
可选查询参数 `now_ms`、`deadline_ms`、`expected_hearths`（逗号分隔）、`min_samples_per_hearth`、`min_coverage_ratio`。返回 `200 OK` 与 `DosingAdvice`：`status`（`READY` / `PROVISIONAL` / `WAITING`）、`flux_ratio_recommendation`、`confidence`、`covered_hearths`、`missing_hearths`、`coverage_ratio`、`overdue`、`rationale` 与 `advice_basis`。

### `GET /api/v1/smelting/state`
返回当前激活规则代际、最新水位线、有效累计样本数、精炼剂配比参数向量、炉膛归约摘要与最近检查点哈希。

### `GET /api/v1/smelting/audit`
返回规则代际历史、提交与撤回审计记录以及离群炉膛隔离事件。

### `POST /api/v1/smelting/rollback`
请求体：
```json
{
  "target_epoch": 1,
  "expected_version": 2,
  "reason": "oxide_spike_recovery"
}
```
返回 `200 OK`（若版本冲突返回 `409 Conflict`），包含新激活规则及累积器隔离确认标志。

## 4. 命令行工具 (`magnesium_flux_accum.cli`)

- `demo`：运行合成镁合金精炼取样端到端对齐演示并输出结构化 JSON 诊断。
- `bench --items N --batches B`：执行吞吐、P95 延迟与 `tracemalloc` 峰值内存基线测试。
- `fault-replay`（别名 `fuzz`）：执行五态等价对拍、迟到炉膛撤回可逆性、高基线缩放与版本回滚故障回放。
- `serve --host H --port P`：启动内置 HTTP 服务。
