<script setup lang="ts">
import { computed, ref } from 'vue'
import { Activity, ChevronLeft, ChevronRight, Columns2 } from '@lucide/vue'
import ModelStudy from './ModelStudy.vue'
import type { Study, Training, TrainingReport } from './api'
import { t } from './locale'

const props = defineProps<{ report: TrainingReport }>()
const selected = ref(props.report.experiments?.at(-1)?.id ?? 'v1')
const view = ref<'detail' | keyof Study>('detail')
const sections = computed(() => ([
  ['cases', t('原始场景', 'Original cases')],
  ['journeys', t('交易回放', 'Transaction replays')],
  ['splits', t('整组留出集', 'Full held-out sets')],
  ['short', t('短句判定', 'Short replies')],
  ['context', t('旧例干扰', 'Obsolete examples')],
] as const).filter(([name]) => props.report.study?.[name]?.length))
const index = ref(0)
const compare = ref(false)
const runs = computed(() => [
  { ...props.report, id: 'v1', label: t('初始实验', 'Initial run') },
  ...(props.report.experiments ?? []),
])
const train = computed(() => runs.value.find(run => run.id === selected.value) ?? runs.value[0])
const statuses = computed<Record<string, string>>(() => ({
  '已完成': t('训练已完成', 'Training complete'),
  '训练中': t('训练中', 'Training'),
  '评测中': t('评测中', 'Evaluating'),
}))
const cohort = computed(() => {
  const business = runs.value.at(-1)!.business
  return business?.matched_previous ? business : undefined
})
function matched(id: string, metric: 'strict_pass' | 'db_consistent') {
  const result = cohort.value
  if (!result?.paired_cases) return '—'
  const row = id === 'v1' ? result.paired.previous : id === runs.value.at(-1)!.id ? result.paired.lora : undefined
  return row ? row[metric] + ' / ' + result.paired_cases : '—'
}
function samePrompts(run: Training) {
  const first = props.report.examples_scored
  return first?.length && first.length === props.report.metrics?.samples &&
    run.metrics?.samples === first.length && run.examples_scored?.length === first.length &&
    run.examples_scored.every((r, i) => r.input === first[i].input && r.target === first[i].target)
}
function selectRun(id: string) {
  selected.value = id
  if (index.value >= (train.value.examples_scored?.length ?? 0)) index.value = 0
}
const pair = computed(() => train.value.examples_scored?.[index.value])
const peers = computed(() => runs.value.flatMap(run => {
  const row = run.examples_scored?.find(item => item.row_id === pair.value?.row_id)
  return row && row.input === pair.value?.input && row.target === pair.value?.target
    ? [{ label: 'LoRA · ' + run.id, output: row.lora }] : []
}))
const predictions = computed(() => compare.value && peers.value.length > 1 ? peers.value : [
  { label: 'Base', output: pair.value!.base },
  { label: 'LoRA · ' + train.value.id, output: pair.value!.lora },
])
const percent = (n: number) => (n * 100).toFixed(1) + '%'
const latency = (ms: number) => (ms / 1000).toFixed(2) + ' s'
const scores = computed(() => [
  ['parsed', t('结构解析成功率', 'Valid output'), percent],
  ['ast_exact', t('指令完全匹配率', 'Exact AST match'), percent],
  ['ast_f1', t('指令与槽位 F1', 'Command & slot F1'), percent],
  ['arq_exact', t('合规检查匹配率', 'Exact ARQ match'), percent],
  ['p50_ms', t('生成耗时 P50', 'Latency P50'), latency],
  ['p95_ms', t('生成耗时 P95', 'Latency P95'), latency],
  ['p99_ms', t('生成耗时 P99', 'Latency P99'), latency],
] as const)

const outcomes = computed(() => [
  ['strict_pass', t('严格通过', 'Strict passes')],
  ['raw_edd_pass', t('通过业务断言', 'Passed EDD checks')],
  ['db_consistent', t('终态一致', 'Matching DB state')],
  ['rejected_cases', t('出现无效生成', 'Cases with a rejection')],
] as const)

const curve = computed(() => {
  const { loss } = train.value
  const peak = Math.max(...loss)
  const points = loss.map((v, i) => [i * 700 / (loss.length - 1), peak ? 170 * (1 - v / peak) : 170].join(','))
  return { peak, points: points.join(' ') }
})
</script>

<template>
  <div class="workspace">
    <div v-if="sections.length" class="wide tools views">
      <button :aria-pressed="view === 'detail'" @click="view = 'detail'">{{ t('训练详情', 'Run details') }}</button>
      <button v-for="[name, label] in sections" :key="name" :aria-pressed="view === name" @click="view = name">{{ label }}</button>
    </div>
    <ModelStudy v-if="view !== 'detail' && report.study" :study="report.study" :view="view" />
    <template v-else>
      <section v-if="runs.length > 1" class="panel run-list">
        <h2>{{ t('LoRA 实验对比', 'LoRA experiments') }}</h2>
        <p>
          {{ t('指令匹配率与 F1 仅对照同一组逐条生成的留出样本。', 'AST match and F1 compare identical, individually decoded held-out prompts.') }}
          <template v-if="cohort">
            {{ t(`业务指标分母为基座与两代适配器在 ${cohort.gpu} 上共同完成的 ${cohort.paired_cases} / ${cohort.total_cases} 个场景。`,
              `Business scores use the ${cohort.paired_cases} of ${cohort.total_cases} cases completed by all three models on ${cohort.gpu}.`) }}
          </template>
          <template v-else>{{ t('暂无同卡三方业务对照。', 'No matched three-model replay yet.') }}</template>
        </p>
        <div class="run-row headers" aria-hidden="true">
          <span>{{ t('选择实验', 'Select a run') }}</span>
          <span>{{ t('指令完全匹配率', 'Exact AST') }}</span><span>{{ t('指令与槽位 F1', 'Command & slot F1') }}</span>
          <span>{{ t('严格通过', 'Strict passes') }}</span><span>{{ t('终态一致', 'Matching DB') }}</span>
        </div>
        <button v-for="run in runs" :key="run.id" class="run-row" :aria-pressed="run.id === train.id" @click="selectRun(run.id)">
          <span class="run-name">
            <strong>{{ run.id }} · {{ run.label }}</strong>
            <small>{{ run.examples.toLocaleString() }} {{ t('条训练样本', 'training examples') }} · {{ run.steps }} {{ t('步', 'steps') }}<template v-if="run.metrics?.samples"> · {{ t('留出', 'Held out') }} {{ run.metrics.samples }}</template></small>
          </span>
          <span><small>{{ t('指令匹配', 'Exact AST') }}</small>{{ samePrompts(run) ? percent(run.metrics!.lora_ast_exact) : '—' }}</span>
          <span><small>F1</small>{{ samePrompts(run) ? percent(run.metrics!.lora_ast_f1) : '—' }}</span>
          <span><small>{{ t('严格通过', 'Strict passes') }}</small>{{ matched(run.id, 'strict_pass') }}</span>
          <span><small>{{ t('终态一致', 'Matching DB') }}</small>{{ matched(run.id, 'db_consistent') }}</span>
        </button>
      </section>
      <section class="panel report">
        <h2><Activity /><span v-if="runs.length > 1" class="mono">{{ train.id }}</span>{{ train.model }}<span class="tag ml">{{ statuses[train.status] ?? train.status }}</span></h2>
        <p v-if="train.notes">{{ train.notes }}</p>
        <p v-else-if="train.dtype">{{ train.dtype }} · {{ t('合成对话指令微调，留出评测采用贪心解码。工作台日常对话仍使用规则编译器。', 'Trained on synthetic instructions and evaluated with greedy decoding. The playground uses rules.') }}</p>
        <dl class="facts">
          <div><dt>{{ t('训练设备', 'Training GPU') }}</dt><dd>{{ train.gpu }}</dd></div>
          <div><dt>{{ t('训练样本', 'Training examples') }}</dt><dd>{{ train.examples.toLocaleString() }}</dd></div>
          <div><dt>{{ t('训练步数', 'Steps') }}</dt><dd>{{ train.steps }}</dd></div>
          <div v-if="train.loss.length"><dt>{{ t('最近一次损失', 'Latest loss') }}</dt><dd>{{ train.loss.at(-1)!.toFixed(4) }}</dd></div>
        </dl>
        <figure v-if="train.loss.length > 1">
          <div class="axis mono"><span>{{ curve.peak.toFixed(3) }}</span><span>0</span></div>
          <svg viewBox="-2 -5 704 180" role="img" :aria-label="t('训练损失曲线', 'Training loss')">
            <path v-for="y in [0, 42.5, 85, 127.5, 170]" :key="y" :d="'M0 ' + y + 'h700'" stroke="var(--line)" />
            <polygon :points="'0,170 ' + curve.points + ' 700,170'" fill="var(--mint)" opacity=".09" />
            <polyline :points="curve.points" fill="none" stroke="var(--mint)" stroke-width="2.5" vector-effect="non-scaling-stroke" />
          </svg>
          <figcaption><span>1</span>{{ t('损失记录序号', 'Loss sample index') }}<span>{{ train.loss.length }}</span></figcaption>
        </figure>
      </section>
      <section class="panel report">
        <h2>{{ t('逐条生成指标', 'Serial decoding') }}</h2>
        <p v-if="!train.metrics?.samples">{{ t('暂无配对评测结果。', 'No paired scores yet.') }}</p>
        <template v-else>
          <p>{{ train.metrics.samples }} {{ t('条留出样本，同一输入分别交给两个模型。', 'paired prompts from the held-out set.') }}</p>
          <table :aria-label="t('微调前后模型对比', 'Base and fine-tuned model comparison')">
            <thead><tr><th scope="col">{{ t('指标', 'Metric') }}</th><th scope="col">Base</th><th scope="col">LoRA</th></tr></thead>
            <tbody>
              <tr v-for="[key, label, format] in scores" :key="key">
                <th scope="row">{{ label }}</th>
                <td>{{ format(train.metrics['base_' + key]) }}</td>
                <td>{{ format(train.metrics['lora_' + key]) }}</td>
              </tr>
            </tbody>
          </table>
          <p>{{ t('P50 是中位耗时。P95 表示 95% 的样本在该时间内完成生成。', 'P50 is the median. At P95, 95% of generations finished within the displayed time.') }}</p>
        </template>
      </section>
      <section v-if="pair && train.examples_scored" class="panel report comparisons" :class="{ wide: !train.business }">
        <div class="tools">
          <h2>{{ t('留出样本对照', 'Held-out examples') }}</h2>
          <button v-if="peers.length > 1" class="outline" :aria-pressed="compare" @click="compare = !compare">
            <Columns2 />{{ t('跨实验对比', 'Compare runs') }}
          </button>
          <div class="tools ml">
            <button :aria-label="t('上一条', 'Previous example')" :disabled="index === 0" @click="index--"><ChevronLeft /></button>
            <select v-model="index" class="mono" :aria-label="t('选择留出样本', 'Select a held-out example')">
              <option v-for="(item, i) in train.examples_scored" :key="item.row_id" :value="i">{{ i + 1 }} / {{ train.examples_scored.length }}</option>
            </select>
            <button :aria-label="t('下一条', 'Next example')" :disabled="index + 1 === train.examples_scored.length" @click="index++"><ChevronRight /></button>
          </div>
        </div>
        <p class="prompt" aria-live="polite">{{ pair.input }}</p>
        <details>
          <summary><ChevronRight class="caret" />{{ t('规则编译器参考输出', 'Reference from the rule compiler') }}</summary>
          <pre :key="pair.row_id">{{ pair.target }}</pre>
        </details>
        <div class="pair">
          <div v-for="{ label, output } in predictions" :key="label">
            <div class="kv">
              <strong>{{ label }}</strong>
              <span :class="{ exact: output.ast_exact }">{{ output.ast_exact
                ? t('指令匹配', 'AST match') : output.parsed ? t('指令有差异', 'AST mismatch') : t('解析失败', 'Parse failure') }}</span>
            </div>
            <pre :key="pair.row_id">{{ output.text }}</pre>
          </div>
        </div>
      </section>
      <section v-if="train.business" class="panel report" :class="{ wide: !pair }">
        <h2>{{ t('模型业务回放', 'Model replays') }}<span v-if="runs.length > 1" class="tag">{{ train.id }}</span></h2>
        <p>{{ train.business.gpu }} · {{ train.business.paired_cases }} / {{ train.business.total_cases }}
          {{ train.business.matched_previous ? t('个场景三方共同完成。', 'cases completed by all three models.') : t('个场景已配对。', 'paired cases.') }}
          {{ t('每个模型各跑一次。严格通过要求业务断言成立，且全程没有被拒绝的生成。', 'One trial per model. Strict passes require the EDD checks to pass with no rejected generations.') }}
        </p>
        <small v-if="!train.business.complete">{{ t('仅计入所有参评模型均已完成的场景。', 'Unpaired cases are excluded.') }}</small>
        <table v-if="train.business.paired_cases">
          <thead><tr><th scope="col">{{ t('场景数', 'Cases') }}</th><th scope="col">Base</th><th scope="col">LoRA</th></tr></thead>
          <tbody>
            <tr v-for="[key, label] in outcomes" :key="key">
              <th scope="row">{{ label }}</th>
              <td>{{ train.business.paired.base[key] }}</td><td>{{ train.business.paired.lora[key] }}</td>
            </tr>
          </tbody>
        </table>
      </section>
    </template>
  </div>
</template>

<style scoped>
.views { padding-bottom: 8px; border-bottom: 1px solid var(--line) }
.views button { padding-inline: 13px }
.wide, .run-list { grid-column: 1 / -1 }
.run-list { padding: 18px 20px }
.run-list p { margin: 6px 0 12px; color: var(--muted); font-size: 13px }
.run-row {
  display: grid; grid-template-columns: 2fr repeat(4, 1fr); gap: 10px; text-align: right;
  width: 100%; padding: 10px 14px; align-items: center; font-variant-numeric: tabular-nums;
}
.headers { font-size: 12px; color: var(--muted); padding-block: 5px }
.run-row > :first-child { text-align: left; padding-left: 21px }
.run-name { position: relative; display: grid; gap: 2px; overflow-wrap: anywhere }
.run-name::before {
  content: ''; position: absolute; top: 5px; left: 0; width: 10px; height: 10px;
  border: 1px solid var(--muted); border-radius: 50%;
}
.run-row[aria-pressed=true] .run-name::before { background: var(--mint); border-color: var(--mint); box-shadow: inset 0 0 0 2px var(--panel) }
.run-row > span:not(.run-name) small { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%) }
.facts { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0 }
dt { font-size: 12px; color: var(--muted) }
dd { margin: 3px 0 0; font-size: 18px; font-weight: 550; font-variant-numeric: tabular-nums; overflow-wrap: anywhere }
figure { display: grid; grid-template-columns: 38px 1fr; gap: 4px 10px }
.axis, figcaption { display: flex; justify-content: space-between; color: var(--muted) }
.axis { flex-direction: column; text-align: right; font-size: 11px }
figcaption { grid-column: 2 }
.comparisons .prompt { color: var(--fg); white-space: pre-wrap }
.comparisons select { padding: 5px 7px; border: 1px solid var(--line); border-radius: 6px; background: var(--raised); color: var(--fg) }
.comparisons summary { font-size: 13px }
.comparisons pre { max-height: 250px; line-height: 1.65 }
.comparisons .kv > span { font-size: 12px; color: #ffbb80 }
.comparisons .kv .exact { color: var(--mint) }
@media (max-width: 760px) {
  .run-list { padding: 14px }
  .views { gap: 4px }
  .views button { font-size: 12px; padding-inline: 7px }
  .facts { grid-template-columns: repeat(2, 1fr) }
  .headers { display: none }
  .run-row { grid-template-columns: repeat(4, 1fr); text-align: left; padding-inline: 10px; gap: 7px }
  .run-name { grid-column: 1 / -1 }
  .run-row > span:not(.run-name) small { position: static; display: block; width: auto; height: auto; clip-path: none; font-size: 11px }
}
</style>
