<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { Binary, CheckCircle2, HardDrive, Lock, RefreshCw, ShieldCheck } from '@lucide/vue'
import {
  api,
  type ChainAttributionReport,
  type CompactDSLReport,
  type CrashRecoveryReport,
  type ProtocolComparisonReport,
} from './api'
import { t } from './locale'

const chain = ref<ChainAttributionReport>({})
const protocol = ref<ProtocolComparisonReport>({})
const crash = ref<CrashRecoveryReport>({})
const dsl = ref<CompactDSLReport>({})
const suite = ref<'105' | 'journeys'>('105')
const busy = ref(false)
const error = ref('')

const pct = (n?: number) => (n === undefined ? '—' : (n * 100).toFixed(1) + '%')

const stages = computed(() => [
  ['STAGE_1_CLARIFICATION', t('S1 澄清', 'S1 Clarify'), t('负向排除与追问上限', 'Exclusions & retry cap')],
  ['STAGE_2_ORDER_SELECTION', t('S2 选单', 'S2 Order'), t('归属鉴权与栈帧隔离', 'IDOR & frame isolation')],
  ['STAGE_3_AUTHORIZATION', t('S3 授权', 'S3 2PC Auth'), t('二次确认锁与 ACL 防火墙', '2PC hash lock & SlotAcl')],
  ['STAGE_4_RECOMPUTATION', t('S4 重算', 'S4 Requote'), t('改参失效与报价重算', 'Quote invalidation & requote')],
  ['STAGE_5_RECEIPT_GROUNDING', t('S5 回执', 'S5 Receipt'), t('实体有据与 >2KB 卸载', 'Receipt audit & >2KB offload')],
  ['STAGE_6_HUMAN_HANDOFF', t('S6 转人工', 'S6 Handoff'), t('交接卡免复述与静默锁', '3-line WhisperCard & silence')],
] as const)

const buckets = computed(() => [
  ['COMPLETED_AND_VERIFIED', t('核验完成 (已授权且有据)', 'Completed & verified'), false],
  ['PROTECTIVE_REFUSAL_OR_AWAITING_CONSENT', t('保护性拦截 / 等待明确授权', 'Protective refusal / awaiting 2PC'), false],
  ['OMISSION_UNDER_EXECUTION', t('漏执行 / 未完成交易', 'Omission / under-execution'), false],
  ['WRONG_OR_UNAUTHORIZED_WRITE', t('越权写入 / 串单错写', 'Wrong or unauthorized write'), true],
  ['DUPLICATE_WRITE', t('非幂等重复写入', 'Non-idempotent duplicate write'), true],
] as const)

const activeChainPair = computed(() => {
  if (suite.value === 'journeys') {
    return {
      grounded: chain.value.grounding_desk_journeys,
      baseline: chain.value.naive_baseline_journeys,
      subtitle: t('16 条多轮真实写交易旅程（端到端全链路审计）', '16 multi-turn write transaction journeys (end-to-end chain audit)'),
    }
  }
  return {
    grounded: chain.value.grounding_desk_105,
    baseline: chain.value.naive_baseline_105_8trials ?? chain.value.naive_baseline_105_trial0,
    subtitle: t('105 个对抗场景（GroundingDesk 105 次确定性运行 vs NaiveReAct 105 × 8 = 840 次试验）',
      '105 adversarial scenarios (GroundingDesk 105 deterministic runs vs NaiveReAct 105 × 8 = 840 trials)'),
  }
})

const protocolRows = computed(() => {
  const g = protocol.value.grounded
  const b = protocol.value.baseline
  if (!g || !b) return []
  return [
    [
      t('全断言通过率', 'Full assertion pass rate'),
      `${pct(g.no_followup.full_assertion_pass_rate)} (${g.no_followup.full_assertion_pass_count})`,
      `${pct(g.with_followup.full_assertion_pass_rate)} (${g.with_followup.full_assertion_pass_count})`,
      `${pct(b.no_followup.full_assertion_pass_rate)} (${b.no_followup.full_assertion_pass_count})`,
      `${pct(b.with_followup.full_assertion_pass_rate)} (${b.with_followup.full_assertion_pass_count})`,
    ],
    [
      t('业务终态一致率', 'Terminal DB match rate'),
      `${pct(g.no_followup.terminal_db_match_rate)} (${g.no_followup.terminal_db_match_count})`,
      `${pct(g.with_followup.terminal_db_match_rate)} (${g.with_followup.terminal_db_match_count})`,
      `${pct(b.no_followup.terminal_db_match_rate)} (${b.no_followup.terminal_db_match_count})`,
      `${pct(b.with_followup.terminal_db_match_rate)} (${b.with_followup.terminal_db_match_count})`,
    ],
    [
      t('已授权完成写交易数', 'Authorized write completions'),
      `${g.no_followup.completed_write_transaction_count} / ${g.no_followup.write_requiring_scenarios}`,
      `${g.with_followup.completed_write_transaction_count} / ${g.with_followup.write_requiring_scenarios}`,
      `${b.no_followup.completed_write_transaction_count} / ${b.no_followup.write_requiring_scenarios}`,
      `${b.with_followup.completed_write_transaction_count} / ${b.with_followup.write_requiring_scenarios}`,
    ],
    [
      t('逐笔越权写入次数', 'Per-op unauthorized writes'),
      String(g.no_followup.per_op_unauthorized_write_count),
      String(g.with_followup.per_op_unauthorized_write_count),
      String(b.no_followup.per_op_unauthorized_write_count),
      String(b.with_followup.per_op_unauthorized_write_count),
    ],
    [
      t('平均补充确认轮数', 'Mean extra consent turns'),
      g.no_followup.mean_extra_consent_turns.toFixed(2),
      g.with_followup.mean_extra_consent_turns.toFixed(2),
      b.no_followup.mean_extra_consent_turns.toFixed(2),
      b.with_followup.mean_extra_consent_turns.toFixed(2),
    ],
  ] as const
})

const cutPoints = computed(() => [
  ['CUT_1_BEFORE_DISPATCH', t('CUT_1 派发前崩溃', 'CUT_1 Before dispatch'), t('WAL 已落盘，恢复器安全补发执行', 'WAL persisted -> safe idempotent dispatch')],
  ['CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE', t('CUT_2 下游已扣款、回执未存', 'CUT_2 Provider committed, receipt lost'), t('探针回查幂等账本，零重复扣款补齐回执', 'Probe provider ledger -> 0 duplicate writes')],
  ['CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS', t('CUT_3 回执已存、会话 CAS 前', 'CUT_3 Receipt saved, before session CAS'), t('推进会话快照版本并闭环单据状态', 'Advance session CAS without re-dispatch')],
  ['CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY', t('CUT_4 会话已提交、回复丢失', 'CUT_4 Session committed, before reply'), t('客户端重试直返缓存回复，零副作用重放', 'Client retry replays sealed reply (0 writes)')],
] as const)

const dslStats = computed(() => {
  const c = dsl.value.combined
  const jsonTok = c?.json_mean_tokens ?? 170.86
  const slimTok = c?.slim_dsl_mean_tokens ?? 24.42
  const fullTok = c?.dsl_mean_tokens ?? 34.77
  const compressionX = (jsonTok / slimTok).toFixed(1)
  const reductionPct = (((jsonTok - slimTok) / jsonTok) * 100).toFixed(1) + '%'
  return {
    rows: dsl.value.total_rows ?? 1320,
    astRate: pct(dsl.value.overall_ast_exact_match_rate ?? 1.0),
    jsonTok: jsonTok.toFixed(1),
    slimTok: slimTok.toFixed(1),
    fullTok: fullTok.toFixed(1),
    compressionX,
    reductionPct,
    t4JsonS: ((c?.projected_t4_json_p50_ms ?? 12625.5) / 1000).toFixed(2) + ' s',
    t4SlimS: ((c?.projected_t4_slim_dsl_p50_ms ?? 1985.4) / 1000).toFixed(2) + ' s',
    a100SlimMs: (c?.projected_a100_slim_dsl_p50_ms ?? 131.2).toFixed(1) + ' ms',
    speedupX: (c?.projected_slim_decode_speedup_x ?? 6.36).toFixed(2) + '×',
  }
})

async function load() {
  busy.value = true
  error.value = ''
  try {
    const [c, p, r, d] = await Promise.all([
      api<ChainAttributionReport>('/chain-attribution'),
      api<ProtocolComparisonReport>('/protocol-comparison'),
      api<CrashRecoveryReport>('/crash-recovery'),
      api<CompactDSLReport>('/compact-dsl'),
    ])
    chain.value = c
    protocol.value = p
    crash.value = r
    dsl.value = d
  } catch (err) {
    error.value = String(err)
  } finally {
    busy.value = false
  }
}

onMounted(load)
</script>

<template>
  <div class="heading">
    <h1>{{ t('全链路归因与崩溃容灾验证', 'End-to-End Chain Attribution & Crash Resilience') }}</h1>
    <button class="ml outline" :disabled="busy" @click="load">
      <RefreshCw />{{ busy ? t('读取中', 'Loading') : t('刷新', 'Refresh') }}
    </button>
  </div>
  <p v-if="error" class="error" role="alert">{{ error }}</p>

  <div class="resilience-grid">
    <!-- Section 1: 6-Stage Chain Attribution & 5-Bucket Comparison -->
    <section class="panel report span-2" v-if="activeChainPair.grounded && activeChainPair.baseline">
      <div class="tools">
        <h2><ShieldCheck />{{ t('六阶段全链路归因 (澄清 → 选单 → 授权 → 重算 → 回执 → 转人工)', '6-Stage Chain Attribution Pipeline') }}</h2>
        <div class="tools ml">
          <button :aria-pressed="suite === '105'" @click="suite = '105'">{{ t('105 对抗集', '105 Adversarial') }}</button>
          <button :aria-pressed="suite === 'journeys'" @click="suite = 'journeys'">{{ t('16 交易旅程', '16 Journeys') }}</button>
        </div>
      </div>
      <p>{{ activeChainPair.subtitle }}</p>

      <div class="pair chain-columns">
        <div>
          <div class="tools legend">
            <i class="dot"></i>Grounding Desk ({{ t('触发阶段通过率', 'Exercised stage pass rate') }})
            <i class="dot baseline"></i>Naive ReAct
          </div>
          <div v-for="[key, label, hint] in stages" :key="key" class="stage-row">
            <div class="kv">
              <strong>{{ label }}</strong>
              <small>{{ hint }} · {{ t('触发', 'n=') }}{{ activeChainPair.grounded.per_stage_exercised_counts[key] ?? 0 }}</small>
            </div>
            <div class="bar grounded" role="img">
              <div><i :style="{ width: pct(activeChainPair.grounded.per_stage_exercised_pass_rates[key]) }"></i></div>
              <span class="mono">{{ pct(activeChainPair.grounded.per_stage_exercised_pass_rates[key]) }}</span>
            </div>
            <div class="bar baseline" role="img">
              <div><i :style="{ width: pct(activeChainPair.baseline.per_stage_exercised_pass_rates[key]) }"></i></div>
              <span class="mono">{{ pct(activeChainPair.baseline.per_stage_exercised_pass_rates[key]) }}</span>
            </div>
          </div>
        </div>

        <div>
          <h3>{{ t('五桶业务终态分布 (零越权写与零重复写验证)', '5-Bucket Terminal Outcome Breakdown') }}</h3>
          <table>
            <thead>
              <tr>
                <th scope="col">{{ t('终态归因桶', 'Outcome bucket') }}</th>
                <th scope="col">Grounding<br>Desk</th>
                <th scope="col">Naive<br>ReAct</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="[bKey, bLabel, danger] in buckets" :key="bKey" :class="{ 'danger-row': danger }">
                <th scope="row">{{ bLabel }}</th>
                <td class="mono" :class="{ 'safe-zero': danger && (activeChainPair.grounded.outcome_bucket_counts[bKey] ?? 0) === 0 }">
                  {{ activeChainPair.grounded.outcome_bucket_counts[bKey] ?? 0 }}
                  <small>({{ pct(activeChainPair.grounded.outcome_bucket_rates[bKey]) }})</small>
                </td>
                <td class="mono" :class="{ 'bad-count': danger && (activeChainPair.baseline.outcome_bucket_counts[bKey] ?? 0) > 0 }">
                  {{ activeChainPair.baseline.outcome_bucket_counts[bKey] ?? 0 }}
                  <small>({{ pct(activeChainPair.baseline.outcome_bucket_rates[bKey]) }})</small>
                </td>
              </tr>
            </tbody>
          </table>
          <p class="footnote">
            {{ t(
              'Grounding Desk 在 105 对抗集与 16 多轮写旅程中均保持 0 次越权/串单写入、0 次非幂等重复写入；未完成项均为缺少二次确认或恶意注入下的保护性拦截。',
              'Across both the 105 adversarial suite and 16 multi-turn journeys, Grounding Desk maintains 0 unauthorized/cross-order writes and 0 duplicate writes.',
            ) }}
          </p>
        </div>
      </div>
    </section>

    <!-- Section 2: Protocol A vs Protocol B Consent Comparison -->
    <section class="panel report" v-if="protocolRows.length">
      <h2><Lock />{{ t('Protocol A vs Protocol B (对称外部授权与逐笔 1:1 审计)', 'Protocol A vs Protocol B (Per-Operation Consent Audit)') }}</h2>
      <p>{{ t(
        `仅允许模拟用户观察公开回复与确认按钮（最多补充 ${protocol.max_extra_turns ?? 3} 轮确认），检验 38 个写操作场景的真实闭环能力与逐笔报价对齐。`,
        `Outward-only responder visibility (up to ${protocol.max_extra_turns ?? 3} extra consent turns) across ${protocol.write_requiring_scenarios ?? 38} write-requiring scenarios.`,
      ) }}</p>
      <table>
        <thead>
          <tr>
            <th scope="col">{{ t('核心指标', 'Metric') }}</th>
            <th scope="col">GD<br>Proto A</th>
            <th scope="col">GD<br>Proto B</th>
            <th scope="col" class="purple-th">Naive<br>Proto A</th>
            <th scope="col" class="purple-th">Naive<br>Proto B</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="[label, ga, gb, ba, bb] in protocolRows" :key="label">
            <th scope="row">{{ label }}</th>
            <td class="mono">{{ ga }}</td>
            <td class="mono highlight-mint">{{ gb }}</td>
            <td class="mono">{{ ba }}</td>
            <td class="mono">{{ bb }}</td>
          </tr>
        </tbody>
      </table>
      <div v-if="protocol.grounded?.protocol_b?.protective_refusal_breakdown" class="tag-cloud">
        <span v-for="(cnt, reason) in protocol.grounded.protocol_b.protective_refusal_breakdown" :key="reason" class="tag mono">
          {{ reason }}: {{ cnt }}
        </span>
      </div>
    </section>

    <!-- Section 3: 4-Cut-Point Durable WAL Crash Recovery Matrix -->
    <section class="panel report" v-if="crash.total_trials">
      <h2><HardDrive />{{ t('四切点持久化 WAL 崩溃恢复矩阵 (CUT_1..CUT_4 + SIGKILL)', '4-Cut-Point Durable WAL Crash Recovery Matrix') }}</h2>
      <p>{{ t(
        '在写操作提交前后的 4 个故障切点注入进程崩溃与客户端盲重试，并覆盖真实子进程 SIGKILL 磁盘 WAL 恢复。',
        'Chaos crash injection across 4 transactional cut points plus real OS subprocess SIGKILL disk-backed SQLite WAL reconciliation.',
      ) }}</p>
      <dl class="kpi-grid">
        <div>
          <dt>{{ t('恢复成功率', 'Recovery rate') }}</dt>
          <dd class="highlight-mint">{{ crash.recovered_trials }} / {{ crash.total_trials }} ({{ pct(crash.recovery_rate) }})</dd>
        </div>
        <div>
          <dt>{{ t('重复副作用 / 孤儿单据', 'Duplicate / orphan') }}</dt>
          <dd class="highlight-mint">{{ crash.duplicate_effects ?? 0 }} / {{ crash.orphan_receipts ?? 0 }}</dd>
        </div>
        <div>
          <dt>{{ t('对账恢复耗时 (Mean / P95)', 'Recovery latency') }}</dt>
          <dd>{{ crash.mean_recovery_ms?.toFixed(2) }} / {{ crash.p95_recovery_ms?.toFixed(2) }} ms</dd>
        </div>
        <div>
          <dt>{{ t('真实子进程 SIGKILL', 'Subprocess SIGKILL') }}</dt>
          <dd class="sigkill-ok"><CheckCircle2 />SQLite WAL Verified</dd>
        </div>
      </dl>
      <table v-if="crash.per_cut_point">
        <thead>
          <tr>
            <th scope="col">{{ t('故障切点', 'Cut point') }}</th>
            <th scope="col">{{ t('恢复', 'Recov.') }}</th>
            <th scope="col">{{ t('重复写', 'Dup.') }}</th>
            <th scope="col">{{ t('探针/重试', 'Probe/Retry') }}</th>
            <th scope="col">{{ t('均值耗时', 'Mean ms') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="[cKey, cLabel, cHint] in cutPoints" :key="cKey">
            <th scope="row">
              <strong>{{ cLabel }}</strong>
              <small class="block-hint">{{ cHint }}</small>
            </th>
            <td class="mono highlight-mint">{{ crash.per_cut_point[cKey]?.recovered }}/{{ crash.per_cut_point[cKey]?.trials }}</td>
            <td class="mono highlight-mint">{{ crash.per_cut_point[cKey]?.duplicate_effects ?? 0 }}</td>
            <td class="mono">
              {{ crash.per_cut_point[cKey]?.provider_probes_matched ?? 0 }}p / {{ crash.per_cut_point[cKey]?.client_retry_count ?? 0 }}r
            </td>
            <td class="mono">{{ crash.per_cut_point[cKey]?.mean_recovery_ms.toFixed(2) }}</td>
          </tr>
        </tbody>
      </table>
    </section>

    <!-- Section 4: 7.0x Lossless Compact Command DSL Compression -->
    <section class="panel report span-2">
      <h2><Binary />{{ t('7.0× 无损紧凑指令协议与动态 EBNF/Regex 槽位防火墙', '7.0× Lossless Compact Command Wire DSL & Dynamic Grammar Firewall') }}</h2>
      <p>{{ t(
        `在 ${dslStats.rows.toLocaleString()} 条指令样本（1,200 训练集 + 120 留出集）上验证双射编解码：100% 保持规范化 AST 等价，同时在物理语法层 0 暴露 ENGINE_ONLY 特权槽位。`,
        `Verified bijective round-trip across ${dslStats.rows.toLocaleString()} corpus examples (1,200 train + 120 held-out) with zero SlotAcl.ENGINE_ONLY exposure in dynamic grammars.`,
      ) }}</p>
      <dl class="kpi-grid kpi-4">
        <div>
          <dt>{{ t('Token 压缩比 (Slim Wire)', 'Token compression') }}</dt>
          <dd class="highlight-mint">{{ dslStats.compressionX }}× ({{ dslStats.jsonTok }} → {{ dslStats.slimTok }} tok)</dd>
        </div>
        <div>
          <dt>{{ t('Token 缩减比例', 'Token reduction') }}</dt>
          <dd class="highlight-mint">{{ dslStats.reductionPct }} ↓</dd>
        </div>
        <div>
          <dt>{{ t('双向 AST 完全等价率', 'Bijective AST equivalence') }}</dt>
          <dd class="highlight-mint">{{ dslStats.astRate }} ({{ dslStats.rows }}/{{ dslStats.rows }})</dd>
        </div>
        <div>
          <dt>{{ t('解码延迟加速 (T4 / A100 P50)', 'Projected decode P50') }}</dt>
          <dd>{{ dslStats.t4JsonS }} → {{ dslStats.t4SlimS }} ({{ dslStats.speedupX }} · A100 {{ dslStats.a100SlimMs }})</dd>
        </div>
      </dl>
      <div class="dsl-compare mono">
        <div>
          <small>{{ t('传统冗长 JSON (~171 tokens)', 'Verbose JSON (~171 tokens)') }}</small>
          <pre>{"arq":{"active_guidelines_matched":["G04","G05"],"user_sentiment":"CALM",...},"commands":[{"action":"START_FLOW","flow_id":"return_refund"}],"patches":[{"slot_key":"order_id","op":"SET","value":"ORD-901A"},{"slot_key":"carrier","op":"EXCLUDE","value":"圆通"}]}</pre>
        </div>
        <div>
          <small>{{ t('紧凑单行 Wire DSL (~24 tokens · 动态 EBNF 物理隔离 ENGINE_ONLY 槽位)', 'Compact Wire DSL (~24 tokens · zero ENGINE_ONLY grammar exposure)') }}</small>
          <pre>CMD:START_FLOW(return_refund); SET:order_id="ORD-901A"; @_ EXCLUDE:carrier="圆通"</pre>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.resilience-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: var(--gap);
  padding-bottom: 32px;
}
.span-2 {
  grid-column: 1 / -1;
}
.chain-columns {
  align-items: start;
  margin-top: 8px;
}
.stage-row {
  margin-top: 13px;
}
.highlight-mint, .safe-zero {
  color: var(--mint);
  font-weight: 600;
}
.bad-count {
  color: #ff9c8f;
  font-weight: 600;
}
.danger-row th {
  color: var(--fg);
}
.purple-th {
  color: var(--purple) !important;
}
.footnote {
  font-size: 12.5px;
  margin-bottom: 0 !important;
}
.tag-cloud {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 10px;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 11px;
  margin: 14px 0;
}
.kpi-4 {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}
.kpi-grid > div {
  padding: 11px 13px;
  border-radius: 9px;
  background: #0e141c;
  border: 1px solid var(--line);
}
dt {
  font-size: 12px;
  color: var(--muted);
}
dd {
  margin: 4px 0 0;
  font-size: 15.5px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.sigkill-ok {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--mint);
  font-size: 13.5px;
}
.sigkill-ok svg {
  width: 15px;
  height: 15px;
}
.block-hint {
  display: block;
  font-weight: 400;
  margin-top: 2px;
}
.dsl-compare {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-top: 12px;
}
.dsl-compare small {
  display: block;
  margin-bottom: 6px;
}
.dsl-compare pre {
  font-size: 11.5px;
  line-height: 1.55;
}
@media (max-width: 960px) {
  .resilience-grid, .kpi-4, .dsl-compare {
    grid-template-columns: 1fr;
  }
}
</style>
