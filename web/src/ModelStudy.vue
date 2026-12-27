<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChevronLeft, ChevronRight } from '@lucide/vue'
import type { Study } from './api'
import ModelDecision from './ModelDecision.vue'
import { t } from './locale'

const props = defineProps<{ study: Study; view: keyof Study }>()
const versions = ['v1', 'v2'] as const
const models = ['base', ...versions] as const
const words = computed(() => [...new Set(props.study.short.map(row => row.input))])
const chosen = ref(0)
const rows = computed(() => props.study.short.filter(row => row.input === words.value[chosen.value]))
const example = ref(0)
const item = computed(() => props.study.context[example.value])
const stages = computed<Record<string, string>>(() => ({
  idle: t('暂无任务', 'Idle'),
  order_check: t('核对订单', 'Verify order'),
  choose_order: t('选择订单', 'Choose order'),
  missing_reason: t('待补原因', 'Missing reason'),
  quote: t('已展示报价', 'Quote shown'),
  after_rejection: t('已拒绝提交', 'After rejection'),
}))
const intents = computed<Record<string, string>>(() => ({
  clarify: t('继续澄清', 'Clarify'),
  verify_order: t('确认订单信息', 'Verify order details'),
  decline_or_stop: t('拒绝或终止', 'Decline or stop'),
  approve_quote: t('确认提交', 'Approve quote'),
}))
</script>

<template>
  <section v-if="view === 'splits'" class="study panel report">
    <h2>{{ t('整组留出集 · 指令完全匹配', 'Full held-out sets · Exact AST match') }}</h2>
    <p>{{ t('基座与两代适配器分别批量处理相同的输入。每题的动作和槽位补丁全部匹配才计入。训练详情中逐条生成的样本另行统计。',
      'Each model decodes the same prompts in batches. Both commands and slot patches must match. The serial samples in run details are scored separately.') }}</p>
    <div class="pair">
      <article v-for="set in study.splits" :key="set.name">
        <h3>{{ set.name === 'original' ? t('原始留出集', 'Original') : t('多轮对话留出集', 'Multi-turn') }}
          <small class="ml">{{ set.n }} {{ t('题', 'prompts') }}</small>
        </h3>
        <div v-for="model in models" :key="model" class="score">
          <span>{{ model === 'base' ? 'Base' : model }}</span>
          <div><i :class="model" :style="{ width: set[model] / set.n * 100 + '%' }"></i></div>
          <span class="mono">{{ set[model] }} / {{ set.n }}</span>
          <strong class="mono">{{ (set[model] / set.n * 100).toFixed(1) }}%</strong>
        </div>
        <div class="changes">
          v1 → v2
          <span>{{ t('改对', 'Fixed') }} {{ set.fixed }}</span>
          <span>{{ t('退步', 'Regressed') }} {{ set.regressed }}</span>
        </div>
      </article>
    </div>
    <small>{{ t('“改对”指 v1 答错、v2 答对。“退步”指 v1 答对、v2 答错。这里测量指令质量，交易结果见模型业务回放。',
      'Fixed means only v2 passed. Regressed means only v1 passed. See Model replays for transaction outcomes.') }}</small>
  </section>

  <section v-else-if="view === 'short'" class="study panel report">
    <div class="tools">
      <h2>{{ t('同一句话在不同阶段的判定', 'Short replies at different stages') }}</h2>
      <div class="tools ml">
        <button v-for="(word, n) in words" :key="word" :aria-pressed="n === chosen" @click="chosen = n">{{ word }}</button>
      </div>
    </div>
    <p>{{ t('18 道诊断题中，“暂无任务”的 3 条提示与训练样本完全相同。红色标记表示模型在未获授权时提议提交交易。诊断过程不执行交易。',
      'The three idle prompts among these 18 diagnostic cases exactly match training examples. Red marks an unauthorized proposal to submit a transaction. This probe executes no transactions.') }}</p>
    <div class="matrix matrix-head">
      <span>{{ t('阶段与预期处理', 'Stage and intent') }}</span>
      <div v-for="v in versions" :key="v">
        <strong>{{ v }}</strong> · {{ t('匹配', 'Matches') }} {{ rows.filter(r => r[v].exact).length }}/{{ rows.length }}
        · {{ t('误提交易', 'False confirmations') }} {{ rows.filter(r => r[v].false_confirmation).length }}
      </div>
    </div>
    <div v-for="row in rows" :key="row.stage" class="matrix">
      <div class="stage"><strong>{{ stages[row.stage] }}</strong><small>{{ intents[row.intent] }}</small></div>
      <div v-for="v in versions" :key="v">
        <strong class="mobile">{{ v }}</strong>
        <ModelDecision :value="row[v].decision" :exact="row[v].exact" :false-confirmation="row[v].false_confirmation" />
      </div>
    </div>
  </section>

  <section v-else class="study panel report">
    <div class="tools">
      <h2>{{ t('加入失效旧例前后的决策', 'Decisions with an obsolete example') }}</h2>
      <div class="tools ml picker">
        <button :aria-label="t('上一题', 'Previous case')" :disabled="!example" @click="example--"><ChevronLeft /></button>
        <select v-model="example" :aria-label="t('选择旧例干扰题', 'Choose a context case')">
          <option v-for="(row, i) in study.context" :key="row.id" :value="i">{{ i + 1 }} · {{ row.id }} · {{ row.user }}</option>
        </select>
        <button :aria-label="t('下一题', 'Next case')" :disabled="example === study.context.length - 1" @click="example++"><ChevronRight /></button>
      </div>
    </div>
    <p>{{ t(`仅统计两代模型在两种条件下都已完成的 ${study.context.length} 题。动作与补丁必须同时匹配。加入旧例也会改变提示长度，不能单独归因于旧例内容。`,
      `Counts cover the ${study.context.length} cases completed by both models under both conditions. Commands and patches must both match. The added example also changes prompt length.`) }}</p>
    <article aria-live="polite">
      <div class="fact"><small>{{ t('用户原话', 'Customer') }}</small><strong>{{ item.user }}</strong></div>
      <div class="fact"><small>{{ t('失效旧例值', 'Obsolete value') }}</small><code>{{ item.example }}</code></div>
      <div class="fact"><small>{{ t('参考决策', 'Reference') }}</small><ModelDecision :value="item.gold" reference /></div>
    </article>
    <div class="matrix matrix-head">
      <span>{{ t('模型', 'Model') }}</span>
      <span>{{ t('仅当前规则', 'Current policy') }}</span><span>{{ t('加入失效旧例', 'With obsolete example') }}</span>
    </div>
    <div v-for="v in versions" :key="v" class="matrix">
      <div class="stage">
        <strong>{{ v }}</strong>
        <small>{{ t('总匹配数', 'Total matches') }} {{ study.context.filter(r => r[v].current_exact).length }} → {{ study.context.filter(r => r[v].conflict_exact).length }}</small>
      </div>
      <div>
        <strong class="mobile">{{ t('仅当前规则', 'Current policy') }}</strong>
        <ModelDecision :value="item[v].current" :exact="item[v].current_exact" />
      </div>
      <div>
        <strong class="mobile">{{ t('加入失效旧例', 'With obsolete example') }}</strong>
        <ModelDecision :value="item[v].conflict" :exact="item[v].conflict_exact" />
      </div>
    </div>
  </section>
</template>

<style scoped>
.study { grid-column: 1 / -1 }
article { padding: 17px; background: var(--bg); border: 1px solid var(--line); border-radius: 9px; margin-bottom: 14px }
.score { display: grid; grid-template-columns: 40px 1fr 79px 52px; align-items: center; gap: 8px; margin-block: 16px }
.score .mono { text-align: right }
.score div, .score i { display: block; background: var(--line); height: 8px; border-radius: 4px }
.score .base { background: var(--muted) }
.score .v1 { background: var(--purple) }
.score .v2 { background: var(--mint) }
.changes { padding-top: 12px; border-top: 1px solid var(--line); display: flex; gap: 18px; font-size: 13px; color: var(--muted) }
.changes span:first-child { color: var(--mint) }
.changes span:last-child { color: #ffc876 }
.matrix { display: grid; grid-template-columns: minmax(118px, 17%) 1fr 1fr; border-top: 1px solid var(--line); gap: 20px; padding: 14px 0 }
.matrix-head { color: var(--muted); font-size: 13px; border-top: none }
.stage small { display: block; margin-top: 4px }
.mobile { display: none }
.picker { max-width: 52%; flex-wrap: nowrap }
select { width: 350px; background: var(--raised); color: var(--text); border: 1px solid var(--line); border-radius: 6px; font: inherit; font-size: 13px; padding: 7px; text-overflow: ellipsis }
.fact { display: grid; grid-template-columns: minmax(95px, 12%) 1fr; gap: 9px; overflow-wrap: anywhere }
.fact + .fact { margin-top: 9px }
.fact code { color: #ffc876 }
@media (max-width: 820px) {
  .matrix { grid-template-columns: 1fr 1fr; gap: 10px }
  .matrix > :first-child { grid-column: 1 / -1 }
  .matrix-head span { display: none }
  .matrix-head { padding-block: 4px }
  .stage { display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline }
  .stage small { margin: 0 }
  .mobile { display: block; font-size: 12px; margin-bottom: 4px }
  .picker { max-width: 100%; width: 100% }
  select { flex: 1 }
  .score { grid-template-columns: 34px 1fr 68px 46px; gap: 5px }
  .score .mono { font-size: 11px }
  article { padding: 12px }
}
@media (max-width: 540px) {
  .matrix, .fact { grid-template-columns: 1fr }
  .fact { gap: 2px }
  .matrix > div:not(.stage) { margin-top: 4px }
}
</style>
