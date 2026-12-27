# Research plan · 研究计划

[English README](README.md) · [中文说明](README.zh-CN.md) · [Evaluation](docs/en/evaluation.md) · [评测方法](docs/zh/evaluation.md)

## 1. Which refusals protect the customer? 哪些停顿是必要的？

The current scripts often end before approval. In [R1-19](docs/reports/failures.md) the user supplies a city without a street address. Record whether the next question is necessary and whether it asks for the missing information. Keep the existing terminal score intact.

Add a second protocol with a scripted customer who can approve, decline, correct or stop. Annotate valid outcomes before running the agents. Score completion, extra turns, writes without valid approval and abandoned drafts separately. Compare strict two-turn confirmation against explicit, fully specified same-turn consent in an isolated replay only.

现有脚本保留原判分，新增可追问的客户脚本。预先标注哪些信息必须补齐、什么条件下允许结束、哪些请求明确拒绝执行。分别报告完成率、额外轮数、未经授权写入和放弃率。单轮同意与二次确认的比较只在隔离回放中进行。

## 2. Can the model generalize beyond teacher templates? 模型能否处理模板之外的表达？

Hold out entire intent combinations and paraphrase families. Include reordered clauses, partial corrections, ambiguous pronouns and conflicting product descriptions. Have two reviewers independently label command targets and critical arguments. Separate disagreements from model failures.

Run the same base model, LoRA, deterministic compiler and a separately configured hosted compiler against identical contexts. Cross unconstrained and schema-constrained generation. Record invalid output, silent fallback, slot precision and recall, wrong-order actions, missed escalations, completed transactions and latency per generated token. Publish decoding settings, revisions, seeds and paired uncertainty intervals by scenario family.

按完整表达模板和意图组合切分，保留代词、纠错和多订单歧义。由两人独立标注目标任务与关键参数。固定上下文比较基座、LoRA、规则和另行配置的托管模型，同时控制约束解码。把无效输出、规则回退、槽位错误和真实业务后果分开统计。先补足人工偏好标注，再考虑使用合成拒绝样本做 DPO。

## 3. What survives a crash? 真实写入后进程崩溃怎么办？

The demo can discard staged orders. A shipping provider can accept an operation while the caller loses its response. Introduce a durable operation ledger keyed by session, frame, version and action. Persist the intended amount or address before dispatch. Reconcile uncertain results by provider receipt before retrying.

Exercise four cut points in a controlled sandbox — before dispatch, after external acceptance, before session commit and after commit before the reply reaches the user. Track duplicate effects, orphan receipts, unresolved states and recovery time. Test the two-write refund and pickup sequence first.

用持久化操作记录保存会话、任务、版本、动作和关键参数。先做退款成功但取件失败的部分成功场景。分别在发出请求前、服务方接收后、会话提交前和回包前中断，再按业务回执对账，记录重复写入、孤立回执、悬而未决的操作及恢复时间。

## 4. Does a handoff reduce repeated questions? 交接能否减少客户复述？

The current card score checks structured fields and silence. In a future consented study, compare redacted handoff cards with and without the receipt trail. Track which facts a specialist asks for again, incorrect reuse of unverified statements, time to resolution and customer corrections. Log only the minimum fields required by the study.

当前交接分数测量字段完整性和 AI 静默。后续在获得授权且脱敏的资料上比较有无回执依据的交接卡，记录重复询问、误信用户自述、解决时长和客户纠正次数。长期记忆的准确性应按跨会话事实更新另做评估。

## 5. What is the real latency budget? 时间花在哪里？

Report separate distributions for input buffering, compiler prefill, decoding, scoped tool calls, commit and delivery. Compare cold and warm starts at fixed prompt and completion lengths, concurrency and hardware. The current twenty-prompt sample is too small for a dependable tail estimate. A 200 ms target requires an explicit boundary, such as time to first token or end of command generation.

先约定 200 毫秒指首个 token 还是整条指令。统一硬件、并发量和输入输出长度，分别测冷启动、热启动、消息等待、预填充、解码、工具访问、提交和传输。当前二十条留出样本只作观察。

## 6. How do policy and dialogue state interact? 如何连接当前流程、历史材料和业务结果？

从客户目标开始看一条完整链路。选择订单、补齐材料、读取工具结果和提交交易分别需要不同的证据。模型提取意图和本轮增量，当前问题限定可解释的短答，订单工具提供可核验的金额与状态。发生更正、订单切换、人工接管或报价变化时，重新判断是否具备提交条件。保留每一轮的模型提议、被拒原因、真实写入和用户可见回执，才能区分“模型说错但被拦住”与“流程走错且已提交”。

第二轮把[同一句话的六个阶段](colab/V2_DATA.md)、[过期特例的影响](colab/CONTEXT_STUDY.md)和[两组完整业务回放](colab/MODEL_EDD.md)并列观察。后续要加入长度相等且无关的历史材料作对照，按订单、语言模板和客户任务整组留出。对一次改动同步检查原任务回退、无效授权、遗漏写入、转接质量和时延。未通过的场景先按最早偏离的步骤归因，另建同类训练案例，保留原题用于回归观察。

Treat order selection, information collection, quoting and confirmation as separate decisions. Preserve the model proposal, rejection reason, actual write and customer receipt for each turn. Replay new and existing tasks together after a change. Separate the effects of longer prompts from the effects of conflicting examples by adding a length-matched neutral condition. Keep evaluation prompts out of future training data and reserve new task families for a fresh evaluation.
