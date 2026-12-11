> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 高铁接触网腕臂金具型号遴选服务 (`catenary_arm_select`)

面向 300–350 km/h 高铁接触网腕臂金具候选遴选的纯 Python 3.11 标准库后端工程。系统围绕多标段微批梯度累积、切批数值不变性、占位金具零贡献隔离、越界载荷拦截及 SQLite WAL 规则版本回滚隔离展开，无任何第三方依赖。

## 本地纯 Python 快速验证

所有单元测试与 CLI 诊断均直接基于本机 Python 3.11+ 标准库运行，无需联网安装依赖：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

执行内置命令行诊断（演示端到端遴选、吞吐与内存基准、五模式一致与回滚故障回放）：

```bash
PYTHONPATH=src python3 -m catenary_arm_select.cli demo
PYTHONPATH=src python3 -m catenary_arm_select.cli bench --items 600 --batches 30
PYTHONPATH=src python3 -m catenary_arm_select.cli fault-replay
PYTHONPATH=src python3 -m catenary_arm_select.cli serve --host 127.0.0.1 --port 18491
```

## 架构与业务模块

代码位于 `src/catenary_arm_select/`，按单向无环依赖（DAG）划分为 8 个独立子包：

- `span_intake`：标段候选微批切分（单条 / 微批 / 整标段 / 乱序 / 标段分片）、占位金具掩码标记、勘测时间窗截断过滤。
- `load_scale`：风载、覆冰、拉出值、张力等特征的大偏移平移不变缩放、传感器哨兵隔离与零方差保护，绑定账本中的激活选型规则版本。
- `fitting_fold`：按规范候选键 `(span_query_id, fitting_sku, survey_ts)` 与精确有理数累加实现跨标段特征统计与梯度归约，确保五种执行模式下结果逐位一致。
- `arm_scorer`：全步归约后再执行 L2 范数裁剪与步长衰减更新，并按确定性并列打破顺序输出每个跨距查询的 Top-K 腕臂金具型号。
- `cantilever_guard`：依据高铁接触网风载弯矩、拉出值净空、线索张力与覆冰工程包络识别越界候选，执行隔离（Quarantine）或降权（Downweight）裁决。
- `line_ledger`：基于 SQLite WAL 的持久化账本（`selection_rule_versions`、`scorer_checkpoints`、`section_commit_log`、`blocked_fittings`），提供版本钉扎、乐观锁冲突检测、幂等提交、迟到标段撤回与版本回滚隔离。
- `select_audit`：提交前后排序漂移与权重变动对账、异常标段暂挂（Hold）拦截及事务化遴选编排。
- `span_replay`：五模式数值对齐回放、占位零泄漏验证、并发回滚脏状态回放与 `tracemalloc` 线性有界内存压测。

## HTTP API 摘要

启动 `serve` 后默认监听 `18491` 端口，提供以下 JSON 接口：

- `GET /healthz`：健康检查与当前激活选型规则版本摘要。
- `GET /routes`：列出已注册路由清单。
- `POST /api/catenary/select`：提交标段腕臂候选集并执行微批梯度累积、安全裁决与 Top-K 遴选。
- `GET /api/catenary/rules`：查询选型规则版本历史与激活检查点。
- `POST /api/catenary/rollback`：将激活规则与模型检查点原子回滚到指定历史版本。
- `GET /api/catenary/audit`：查询标段提交记录、被拦截金具与最近对账摘要。

详细设计见 [docs/DESIGN.md](docs/DESIGN.md)，数据契约与接口字段见 [docs/SPEC.md](docs/SPEC.md)。

## 可选容器化部署

如需在容器环境中启动 HTTP 服务，可在项目根目录执行：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18491/healthz
```
