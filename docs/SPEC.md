# 数据契约与接口规范 (`catenary_arm_select`)

## 1. 核心业务对象：`ArmCandidate`

每条高铁接触网腕臂金具候选记录包含以下字段：

| 字段名 | 类型 | 单位 / 取值说明 |
|---|---|---|
| `span_query_id` | `str` | 跨距选型查询编号（如 `SPAN-JINGHU-K124-03`） |
| `fitting_sku` | `str` | 腕臂金具型号编码（如 `ARM-350-AL70-A1`） |
| `section_id` | `str` | 所属线路标段编号（如 `SEC-01`） |
| `design_speed_kmh` | `float` | 线路设计时速（km/h，典型值 `250.0`–`350.0`） |
| `span_length_m` | `float` | 接触网跨距长度（m，典型值 `40.0`–`65.0`） |
| `wind_load_kn` | `float` | 计算设计风载（kN，典型值 `0.8`–`5.5`） |
| `ice_thickness_mm` | `float` | 设计覆冰厚度（mm，典型值 `0.0`–`20.0`） |
| `stagger_mm` | `float` | 接触线拉出值（mm，典型值 `-300.0`–`300.0`） |
| `tension_kn` | `float` | 接触线与承力索综合张力（kN，典型值 `20.0`–`35.0`） |
| `suitability_score` | `float` | 历史试验或力学仿真适配度目标分（`[0.0, 1.0]`） |
| `section_weight` | `float` | 标段样本权重（非负，默认 `1.0`；占位项固定视为 `0.0`） |
| `is_placeholder_sku` | `bool` | 是否为定长微批填充的占位金具槽位 |
| `survey_ts` | `int` | 勘测采集 Unix 时间戳（秒） |

6 维模型特征顺序固定为：
`("design_speed_kmh", "span_length_m", "wind_load_kn", "ice_thickness_mm", "stagger_mm", "tension_kn")`。

## 2. 传感器哨兵与安全包络约束

- 传感器缺测哨兵集合：`{-999.0, -9999.0, 99999.0}` 以及非有限浮点值（`NaN`、`±Inf`）。
- 默认接触网安全包络（`CantileverEnvelope`）：
  - 最大允许设计风载 `max_wind_load_kn = 6.5` kN
  - 最大允许覆冰厚度 `max_ice_thickness_mm = 25.0` mm
  - 最大允许拉出值绝对值 `max_abs_stagger_mm = 400.0` mm
  - 综合张力允许区间 `[15.0, 42.0]` kN
  - 风冰联合弯矩上限 `max_bending_index = 420.0`
  - 稳健 MAD 离群 z-score 降权阈值 `mad_z_threshold = 3.5`

## 3. SQLite WAL 持久化表结构

账本数据库默认开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA foreign_keys=ON`，包含 4 张表：

1. `selection_rule_versions`：选型规则版本表（规则版本号、线路走廊、偏移/缩放参数 JSON、L2 正则、裁剪阈值、步长与衰减率、乐观锁版本号 `lock_revision`、状态 `ACTIVE`/`SUPERSEDED`/`ROLLED_BACK`）。
2. `scorer_checkpoints`：精排权重检查点表（关联 `rule_version`、提交序号、6 维权重向量 JSON、偏置、归约梯度范数、有效样本数、权重和、状态哈希、激活标记）。
3. `section_commit_log`：标段提交幂等日志表（`commit_key` 主键、标段号、规则版本、批摘要 `batch_digest`、候选总数、有效数、状态 `COMMITTED`/`RETRACTED`/`ROLLED_BACK`、权重增量与偏置增量）。
4. `blocked_fittings`：越界拦截与降权审计表（查询编号、金具型号、标段号、规则版本、违规类型、裁决动作 `QUARANTINE`/`DOWNWEIGHT`、惩罚系数、实测值与阈值）。

## 4. HTTP JSON 接口规范

默认监听端口：`18491`。

- `GET /healthz`
  - 响应 `200`：`{"status": "ok", "service": "catenary_arm_select", "active_rule_version": "...", "checkpoint_seq": 0}`
- `GET /routes`
  - 响应 `200`：`{"routes": ["GET /healthz", "GET /routes", "POST /api/catenary/select", "GET /api/catenary/rules", "POST /api/catenary/rollback", "GET /api/catenary/audit"]}`
- `POST /api/catenary/select`
  - 请求体：`{"commit_key": "...", "section_id": "SEC-01", "mode": "micro_batch", "batch_size": 4, "top_k": 3, "expected_lock_revision": 1, "candidates": [...]}`
  - 响应 `200`：包含 `audit_status`（`COMMITTED`/`IDEMPOTENT_REPLAY`/`HELD`）、`rule_version`、`checkpoint_seq`、`weights`、`bias`、`rankings`、`drift_metrics`、`blocked_count`。
  - 错误响应：`400`（参数缺失或非法）、`409`（乐观锁或幂等摘要冲突）。
- `GET /api/catenary/rules`
  - 响应 `200`：`{"active_rule": {...}, "rules": [...], "active_checkpoint": {...}}`
- `POST /api/catenary/rollback`
  - 请求体：`{"target_rule_version": "rule-v1", "reason": "revert noisy corridor update"}`
  - 响应 `200`：回滚后的激活规则、检查点与被标记为 `ROLLED_BACK` 的版本数量。
- `GET /api/catenary/audit`
  - 查询参数可选 `section_id`、`limit`。
  - 响应 `200`：`{"commits": [...], "blocked_fittings": [...], "summary": {...}}`

## 5. CLI 命令规范

入口：`python3 -m catenary_arm_select.cli`

- `demo`：在临时 SQLite WAL 库上生成多标段接触网候选数据，执行遴选与排名并打印 JSON 摘要。
- `bench --items <N> --batches <B>`：运行流式分批归约吞吐与 `tracemalloc` 峰值内存基准并打印 JSON 指标。
- `fault-replay`：执行五模式一致校验、占位槽零泄漏、大偏移平移不变性、零方差与并发回滚隔离回放并打印断言结果。
- `serve --host <HOST> --port <PORT>`：启动标准库多线程 HTTP 服务。
