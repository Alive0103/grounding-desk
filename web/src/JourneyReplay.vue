<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChevronRight } from '@lucide/vue'
import CasePicker from './CasePicker.vue'
import type { Journey } from './api'
import { t } from './locale'

const props = defineProps<{ journeys: Journey[] }>()
const models = ['base', 'v1', 'v2'] as const
const label = (id: string) => id === 'base' ? 'Base' : id
const model = ref<typeof models[number]>('v2')
const index = ref(0)
const journey = computed(() => props.journeys[index.value])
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
      <h2>{{ t('多轮交易回放', 'Multi-turn transaction replays') }}</h2>
      <CasePicker v-model="index" :label="t('选择交易场景', 'Select a transaction')"
        :options="journeys.map(row => row.id + ' · ' + row.title)" />
    </div>
    <p>{{ t('合成对话在独立沙盒中运行，结果不计入原 105 题。严格通过要求业务检查与写入核验均通过，且全程没有模型输出被拒。',
      'Synthetic dialogues run in isolated sandboxes, separate from the original 105 cases. A strict pass requires all business and write checks to pass with no rejected model output.') }}</p>
    <div class="tools totals">
      <small>{{ t('全组严格通过', 'Strict passes across cases') }}</small>
      <span v-for="{ id, passed } in results" :key="id">{{ label(id) }} <strong>{{ passed }} / {{ journeys.length }}</strong></span>
    </div>

    <div class="tools goal" aria-live="polite">
      <strong>{{ journey.id }} · {{ journey.title }}</strong>
      <small>{{ t('预期写入', 'Expected writes') }}</small>
      <code class="mono">{{ journey.expected.join(' → ') || t('无写入', 'None') }}</code>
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
.reply { color: var(--text) }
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
