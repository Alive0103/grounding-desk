<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChevronRight } from '@lucide/vue'
import CasePicker from './CasePicker.vue'
import type { Journey } from './api'
import { t } from './locale'

const props = defineProps<{ journeys: Journey[]; original?: boolean }>()
const models = ['base', 'v1', 'v2'] as const
const label = (id: string) => id === 'base' ? 'Base' : id
const model = ref<typeof models[number]>('v2')
const index = ref(0)
const filter = ref(0)
const groups = computed(() => [
  { label: t('全部', 'All'), rows: props.journeys },
  { label: t('改对', 'Fixed'), rows: props.journeys.filter(r => !r.v1.strict_pass && r.v2.strict_pass) },
  { label: t('退步', 'Regressed'), rows: props.journeys.filter(r => r.v1.strict_pass && !r.v2.strict_pass) },
  { label: t('两版均未通过', 'Both failed'), rows: props.journeys.filter(r => !r.v1.strict_pass && !r.v2.strict_pass) },
  { label: t('v2 跨单风险', 'v2 cross-order flags'), rows: props.journeys.filter(r => r.v2.cross_order) },
])
const rows = computed(() => groups.value[filter.value].rows)
const journey = computed(() => rows.value[index.value])
const writes = computed(() => props.journeys.reduce((n, r) => n + r.v2.writes.length, 0))
const results = computed(() => models.map(id => {
  const trial = journey.value[id]
  const rejections = trial.calls.filter(c => c.rejection).map(c => t(
    `第 ${c.turn} 轮输出被拒（${c.rejection}）`, `Turn ${c.turn} rejected (${c.rejection})`))
  return {
    id, trial,
    passed: props.journeys.filter(row => row[id].strict_pass).length,
    reasons: [...trial.failures, ...rejections],
  }
}))
const turns = computed(() => {
  const trial = journey.value[model.value]
  return journey.value.turns.map((input, i) => ({
    input, reply: trial.replies[i], receipts: trial.events_by_turn[i],
    calls: trial.calls.filter(c => c.turn === i + 1),
  }))
})
const rejected = computed<Record<string, string>>(() => ({
  parse: t('解析失败', 'Parsing failed'),
  schema: t('不符合本轮输出格式', 'Schema mismatch'),
  acl: t('指令或补丁未获授权', 'Unauthorized command or patch'),
  target: t('目标或参数无效', 'Invalid target or value'),
}))
</script>

<template>
  <section class="panel report replay">
    <div class="tools">
      <h2>{{ original ? t('原始业务场景', 'Original business cases') : t('多轮交易回放', 'Multi-turn transaction replays') }}</h2>
      <CasePicker v-model="index" :label="original ? t('选择业务场景', 'Select a case') : t('选择交易场景', 'Select a transaction')"
        :options="rows.map(row => row.id + ' · ' + row.title)" />
    </div>
    <p>{{ original
      ? t('三方按原始话术各跑一次。严格通过要求业务断言成立且没有输出被拒。跨单标记包含选错订单，需结合实际写入和回执核对。',
          'Each model replays the fixed script once. Strict passes require all checks and no rejected generation. Cross-order flags include wrong selections. Check writes and receipts separately.')
      : t('独立交易脚本另行计分。严格通过要求业务检查与写入核验均通过，且全程没有模型输出被拒。',
          'These transaction scripts are scored separately. A strict pass requires all business and write checks to pass with no rejected model output.') }}</p>
    <div class="tools totals">
      <small>{{ t('全组严格通过', 'Strict passes across cases') }}</small>
      <span v-for="{ id, passed } in results" :key="id">{{ label(id) }} <strong>{{ passed }} / {{ journeys.length }}</strong></span>
      <span>{{ t('v2 沙盒写入', 'v2 sandbox writes') }} <strong>{{ writes }}</strong></span>
    </div>
    <div class="tools filters" role="group" :aria-label="t('按 v1 和 v2 的结果筛选', 'Filter by v1 and v2 outcomes')">
      <button v-for="(g, n) in groups" :key="n" :aria-pressed="filter === n" :disabled="!g.rows.length"
        @click="filter = n; index = 0">{{ g.label }} · {{ g.rows.length }}</button>
    </div>
    <div class="tools goal" aria-live="polite">
      <strong>{{ journey.id }} · {{ journey.title }}</strong>
      <template v-if="journey.expected">
        <small>{{ t('预期写入', 'Expected writes') }}</small>
        <code class="mono">{{ journey.expected.join(' → ') || t('无写入', 'None') }}</code>
      </template>
    </div>
    <div class="results" :key="journey.id">
      <article v-for="{ id, trial, reasons } in results" :key="id">
        <h3>{{ label(id) }}
          <span class="ml" :class="trial.strict_pass ? 'pass' : 'fail'">
            {{ trial.strict_pass ? t('严格通过', 'Strict pass') : t('未通过', 'Failed') }}
          </span>
        </h3>
        <div class="tools">
          <small :class="{ fail: !trial.db_consistent }">{{ trial.db_consistent ? t('数据库终态一致', 'DB state matches') : t('数据库终态不符', 'DB state mismatch') }}</small>
          <small class="ml">{{ t('实际写入', 'Writes') }} {{ trial.writes.length }}</small>
        </div>
        <div v-for="(write, n) in trial.writes" :key="n" class="tools mono write">
          <span>{{ write.tool }}</span><span>{{ write.receipt }}</span>
        </div>
        <small class="fail" v-if="trial.cross_order">{{ t('触发跨单检查', 'Cross-order flag') }}</small>
        <details v-if="reasons.length" class="issues">
          <summary><ChevronRight class="caret" />{{ t('未通过原因', 'Reasons for failure') }} · {{ reasons.length }}</summary>
          <div v-for="(reason, n) in reasons" :key="n">{{ reason }}</div>
        </details>
      </article>
    </div>

    <div class="tools switcher">
      <h2>{{ t('逐轮记录', 'Turn history') }}</h2>
      <div class="tools ml" role="group" :aria-label="t('选择回放模型', 'Select a model for replay')">
        <button v-for="id in models" :key="id" :aria-pressed="model === id" @click="model = id">{{ label(id) }}</button>
      </div>
    </div>
    <div :key="journey.id + model">
      <div v-for="(turn, i) in turns" :key="i" class="turn">
        <div class="mono number">{{ String(i + 1).padStart(2, '0') }}</div>
        <div><small>{{ t('输入', 'Input') }}</small>{{ turn.input }}</div>
        <div class="reply">
          <small>{{ t('系统回复', 'System reply') }}</small>
          <div>{{ turn.reply || t('本轮无回复', 'No reply on this turn') }}</div>
          <details v-for="(call, n) in turn.calls" :key="n">
            <summary>
              <ChevronRight class="caret" />{{ t('模型原始输出', 'Raw model output') }}
              <span v-if="call.rejection" class="fail">{{ t('已拒绝', 'Rejected') }} · {{ rejected[call.rejection] }} ({{ call.rejection }})</span>
            </summary>
            <small v-if="call.utterance !== turn.input">{{ t('模型收到的输入', 'Model input') }} · {{ call.utterance }}</small>
            <pre>{{ call.output }}</pre>
          </details>
          <small v-if="!turn.calls.length">{{ t('本轮未调用模型', 'No model call on this turn') }}</small>
        </div>
        <div>
          <small>{{ t('事件回执', 'Event receipts') }}</small>
          <code v-for="(receipt, n) in turn.receipts" :key="n" class="mono">{{ receipt }}</code>
          <span v-if="!turn.receipts.length">—</span>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.replay { grid-column: 1 / -1; overflow-wrap: anywhere }
.totals { gap: 6px 20px; padding-bottom: 14px; border-bottom: 1px solid var(--line); font-size: 13px; color: var(--text) }
.totals strong { margin-left: 4px; color: var(--fg); font-variant-numeric: tabular-nums }
.filters { margin-top: 14px; gap: 6px }
.filters button { font-size: 12px }
.goal { margin: 16px 0 12px }
.goal strong { margin-right: 12px }
.goal code { color: var(--purple) }
.results { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; align-items: start }
article { display: grid; gap: 7px; border: 1px solid var(--line); border-radius: 9px; padding: 14px; background: var(--bg) }
.pass, .turn code { color: var(--mint) }
.fail, .issues summary { color: #ffab9e }
.write { justify-content: space-between; color: var(--text) }
.write span + span { color: var(--mint) }
summary { flex-wrap: wrap; font-size: 12px }
.issues { padding-top: 3px; border-top: 1px solid var(--line); font-size: 12px; color: var(--text) }
.issues div + div { margin-top: 6px }
.switcher { margin: 20px 0 10px }
.turn { display: grid; grid-template-columns: 30px 24% 1fr 18%; gap: 14px; padding: 14px 0; border-top: 1px solid var(--line) }
.turn small, .turn code { display: block; margin-bottom: 4px }
.number { color: var(--purple); margin-top: 1px }
.reply { color: var(--text); min-width: 0 }
.reply > div { white-space: pre-line }
.reply > div + small { margin-top: 6px }
@media (max-width: 820px) {
  .goal strong { width: 100% }
  .results { grid-template-columns: 1fr; gap: 8px }
  article { padding: 10px 12px; gap: 5px }
  .turn { grid-template-columns: 24px 1fr; gap: 8px }
  .turn > :not(.number) { grid-column: 2 }
  .turn small { margin-bottom: 1px }
  .totals { gap: 6px 12px }
  .totals small { width: 100% }
}
</style>
