# RecFunnel

[English](README.md) | 简体中文 | [技术报告](docs/technical-report.zh-CN.md) | [接入协议](docs/industrial-protocol.md)

<img src="docs/assets/recfunnel-hero.svg" alt="多阶段推荐漏斗归因流程" width="100%" />

多阶段推荐漏斗损失归因工具。它回答一个具体问题：高价值候选在召回、粗排还是精排阶段被过滤，应该改模型还是扩容量。

## 业务问题

精排只能处理上游保留下来的候选。最终指标下降时，如果没有全链路候选日志，团队容易继续调精排或统一扩大预算，但真实损失可能来自召回源覆盖、粗排目标错配或阶段容量不足。

RecFunnel 对同一请求的完整候选集合做阶段存活分析，输出：

- 每阶段正样本、业务效用和 teacher top-k 的条件存活率；
- 新品、长尾、高价值候选及召回源的损失位置；
- 固定候选预算下的效果前沿；
- 修复前后候选集合、召回集合和各阶段预算不变量。

核心产物是损失台账和同预算回放证据，不是仓库内置的线性模型。

## 使用前提

必须采集代表性全流量样本中的完整候选集合，包括最终没有曝光的阶段负样本。只导出曝光日志无法判断物料在哪一层被过滤。

每行是一个 `(request_id, item_id)`：

```text
request_id,user_id,item_id,split,source,label,utility,teacher_score,
recall_score,prerank_score,rank_score,
kept_recall,kept_prerank,kept_rank
```

`utility` 由业务共同定义，可以组合点击、成交、利润、长期价值和体验成本。teacher 必须来自稳定、可解释的下游目标，不能使用未来信息。

## 先做归因

```bash
python3 -m pip install -e .

recfunnel diagnose /secure/full_flow.csv \
  --out-dir /secure/funnel_review \
  --teacher-k 20
```

评审时重点看三类结论：

| 结论 | 处理方式 |
|---|---|
| 同预算前沿仍明显改善 | 优先修模型或目标对齐 |
| 增加少量预算收益明显、同预算无解 | 评估容量、延迟和机器成本 |
| 损失分散且置信度不足 | 不立项，先补日志和样本 |

## 同预算修复回放

仓库提供一个无依赖线性学生，用来验证“阶段可用特征训练—锁定召回集合—保持逐请求预算—重新回放”的协议：

```bash
recfunnel distill /secure/full_flow.csv \
  --out-dir /secure/repaired_review \
  --epochs 30 --alpha 0.75 --bootstrap 2000
```

真实生产中应替换为业务已有的粗排/召回训练框架。内置学生只是可审计参考实现，不是推荐的工业模型。`distill` 会强制训练特征存在且有限，并要求独立的 `train`、`eval` 切分；缺失时直接拒绝执行。修复结果按请求配对、按用户聚类 bootstrap；只有逐请求预算不变量成立且 rank utility recall 增量置信区间下界大于 0，才输出 `replay_evidence_pass=true`。

## 上线收益口径

只有满足以下条件，才能把结果提交给 Leader：

1. 相同请求、候选 universe、召回集合和逐请求预算；
2. eval 上高价值、新品、长尾的 utility recall 有稳定改善；
3. 目标阶段 P99 延迟、QPS 和机器成本不增加或在批准预算内；
4. shadow 中离线/在线特征、分数和选择集合一致；
5. canary 和随机实验验证核心业务指标及供给护栏。

建议汇报指标是“固定预算下挽回的业务效用”和“避免的扩容成本”，不是 teacher retention 本身。

## 当前边界

- 归因说明损失发生在哪里，不证明修复具有线上因果收益；
- teacher 一致性不等于 GMV、时长或长期价值；
- 内置学生只验证协议，不能代表公司生产粗排模型；
- 合成数据只用于测试，仓库不声称任何线上收益；
- 大规模执行仍需要数仓/Spark adapter。

```bash
make test
```

路线图见 [ROADMAP.md](ROADMAP.md)，许可证为 MIT。
