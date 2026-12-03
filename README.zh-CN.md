<div align="center">
  <img src="docs/assets/recfunnel-hero.svg" alt="RecFunnel" width="880" />
  <p><strong>找到相关性死在哪里，修复真正杀死它的阶段。</strong></p>
  <p><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="docs/technical-report.zh-CN.md">完整技术报告</a></p>
</div>

RecFunnel 是面向工业多阶段推荐系统的**机会损失归因与同预算修复工具箱**。它不再只问“最终 AUC 是否涨了”，而是回答：

> 高价值商品在哪个阶段被不可逆地过滤？在不增加候选预算和算力的前提下，能否修复？

## 为什么值得做

召回、粗排、精排、重排通常独立训练，样本分布、特征可用性和优化目标均不同。精排再强，也救不回上游已经消失的商品。工业团队最常见的误区是继续调精排或扩大所有阶段预算，但真正问题可能是粗排偏流行、召回源覆盖错误，或阶段目标完全不一致。

RecFunnel 把问题闭环做成一条可审计链路：

```text
全流量样本 → 数据契约校验 → 分阶段效用损失 → 人群/货源/新老品归因
                                               ↓
阶段可用特征蒸馏 ← 锁定预算离线回放 ← 预算-效果前沿
```

## 五分钟跑通

```bash
git clone https://github.com/wanglizhi-817/recfunnel.git
cd recfunnel
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
recfunnel all --out-dir artifacts
```

v0.1 的确定性演示数据为 240 个请求、每请求 70 个候选，故意注入“粗排过度偏好流行度”的缺陷。严格保持每请求各阶段候选数不变时：

| 指标 | 基线 | 修复后 | 绝对变化 |
|---|---:|---:|---:|
| 粗排 teacher@5 保留率 | 67.78% | 99.17% | +31.39pp |
| 最终 teacher@5 保留率 | 67.50% | 98.06% | +30.56pp |
| 最终效用召回 | 20.28% | 21.52% | +1.24pp |
| 新品最终效用召回 | 21.75% | 25.07% | +3.31pp |
| 长尾最终效用召回 | 4.69% | 12.40% | +7.71pp |

以上是**合成数据可复现实验，不是线上收益承诺**。项目的价值在于给真实业务提供统一的数据、归因、修复和验收契约。

## 核心产物

- 损失台账：每阶段正样本、效用、teacher top-k 的条件存活率和增量损失。
- 切片归因：新品、长尾、高价值、召回源分别在哪一层死亡。
- 预算前沿：判断是模型错配还是容量不足。
- 同预算修复：仅替换粗排选择，保持每个请求 recall/pre-rank/rank 预算一致。
- 可审计模型：零运行时依赖的线性蒸馏学生，模型直接保存为 JSON。
- 治理产物：JSON/CSV/HTML 报告、数据校验、回归测试和上线门禁。

## 数据接入

每行表示一个 `(request_id, item_id)` 候选，最小字段：

```text
request_id,user_id,item_id,split,source,label,utility,teacher_score,
recall_score,prerank_score,rank_score,kept_recall,kept_prerank,kept_rank
```

必须采集代表性的全流量/全链路样本，而不是只记录曝光；否则无法观察“死掉的商品”。`utility` 应由业务共同定义，可由点击、成交、利润、长期价值和体验约束组成。完整的延迟标签、去偏、泄漏和抽样要求见[工业接入协议](docs/industrial-protocol.md)。

## 使用命令

```bash
recfunnel demo --out artifacts/fullflow.csv
recfunnel diagnose artifacts/fullflow.csv --out-dir artifacts/baseline
recfunnel distill artifacts/fullflow.csv --out-dir artifacts/distilled --epochs 30 --alpha .75
make test
```

## 工业落地边界

- 日志归因描述“在哪里损失”，不能单独证明因果收益。
- teacher 一致性只是阶段对齐诊断，不等价于最终业务目标。
- 合成数据证明机制，不替代真实流量回放。
- 离线回放看不到供给反馈、用户适应、校准漂移和生态变化。
- 上线必须经过影子、灰度、熔断、业务护栏和随机实验。

## 推荐落地顺序

先用 0.1%–1% 代表性流量只读采样，跑损失归因并由召回、排序、工程和业务四方评审；确认损失集中且可解释后，再使用目标阶段可用特征训练学生；锁定流量和预算回放；最后进入影子与 A/B。详细决策门见[中文技术报告](docs/technical-report.zh-CN.md)。

## 参与建设

路线图见 [ROADMAP.md](ROADMAP.md)。欢迎贡献匿名数据契约、真实失败模式、特征适配器、偏差校正和大规模计算后端。提交前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

MIT，见 [LICENSE](LICENSE)。
