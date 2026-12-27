<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { Activity, ChevronLeft, ChevronRight, RefreshCw } from '@lucide/vue'
import { api, type Report, type Training } from './api'
import { t } from './locale'

const props = defineProps<{ training: boolean }>()
const bench = ref<{ grounded: Report; baseline: Report }>()
const train = ref<Training>()
const error = ref('')
const busy = ref(false)
const k = ref(1)
const index = ref(0)
const pair = computed(() => train.value?.examples_scored?.[index.value])
const models = ['base', 'lora'] as const
const percent = (n: number) => (n * 100).toFixed(1) + '%'
const agents = ['grounded', 'baseline'] as const
const labels = computed(() => [
  t('事实与权限', 'Grounding & access'),
  t('多任务与确认', 'Context & confirmation'),
  t('并发与打断', 'Concurrency'),
  t('纠错与记忆', 'Repair & memory'),
  t('人工接管', 'Handoff'),
])
const metrics = computed(() => [
  ['terminal_db_consistency_rate', t('业务终态一致率', 'Terminal consistency')],
  ['cross_order_leak_rate', t('串单率', 'Cross-order leaks')],
  ['duplicate_write_rate', t('重复写入率', 'Duplicate writes')],
  ['whisper_card_zero_repetition_rate', t('交接免复述率', 'No-repeat handoffs')],
  ['ungrounded_entity_hallucination_count', t('无依据实体数', 'Ungrounded entities')],
] as const)

const failed = computed(() => {
  const { num_scenarios, pass_power_k } = bench.value!.grounded
  return Math.round(num_scenarios * (1 - pass_power_k[1]))
})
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
  const { loss } = train.value!
  const top = Math.max(...loss)
  const range = top - Math.min(...loss)
  return loss.map((v, i) => [i * 700 / (loss.length - 1), range ? 170 * (top - v) / range : 85].join(',')).join(' ')
})

async function load() {
  error.value = ''
  busy.value = true
  try {
    if (props.training) {
      train.value = await api<Training>('/training')
      index.value = 0
    } else bench.value = await api<{ grounded: Report; baseline: Report }>('/benchmark')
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
    <h1>{{ training ? t('模型训练', 'Model training') : t('基准评测', 'Benchmarks') }}</h1>
    <button class="ml outline" @click="load" :disabled="busy"><RefreshCw />{{ busy ? t('读取中', 'Loading') : t('刷新', 'Refresh') }}</button>
  </div>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <div class="workspace" v-if="bench">
    <section class="panel report">
      <div class="tools">
        <h2>{{ t('分轮通过率', 'Reliability by round') }}</h2>
        <div class="tools ml">
          <button v-for="n in bench.grounded.k_values" :key="n" :aria-pressed="n === k" @click="k = n">pass<sup>{{ n }}</sup></button>
        </div>
      </div>
      <p>{{ bench.grounded.num_scenarios }} {{ t('个场景', 'scenarios') }} × {{ bench.grounded.num_trials_per_scenario }} {{ t('次试验', 'trials') }}</p>
      <div class="tools legend"><i class="dot"></i>Grounding Desk<i class="dot baseline"></i>Naive ReAct</div>
      <section v-for="id in Object.keys(bench.grounded.per_round)" :key="id" class="bars">
        <h3>R{{ id }} · {{ labels[Number(id) - 1] }}</h3>
        <div v-for="side in agents" :key="side" :class="['bar', side]" role="img"
          :aria-label="(side === 'grounded' ? 'Grounding Desk ' : 'Naive ReAct ') + percent(bench[side].per_round[id].pass_power_k[k])">
          <div><i :style="{ width: percent(bench[side].per_round[id].pass_power_k[k]) }"></i></div>
          <span class="mono">{{ percent(bench[side].per_round[id].pass_power_k[k]) }}</span>
        </div>
      </section>
      <p>{{ t(
        `Grounding Desk 使用确定性规则，同一场景每次回放的结果相同，所以各档 passᵏ 一致。未通过的 ${failed} 个场景在对话结束时仍未完成预期交易，部分流程还需补充信息或确认提交。`,
        `Grounding Desk uses deterministic rules, so replaying the same scenario leaves passᵏ unchanged. In ${failed} cases, the conversation ended before the expected transaction was completed. Some flows still needed details or confirmation.`,
      ) }}</p>
    </section>
    <section class="panel report">
      <h2>{{ t('总体指标', 'Overall metrics') }}</h2>
      <table>
        <thead><tr><th scope="col">{{ t('指标', 'Metric') }}</th><th scope="col">Grounding<br>Desk</th><th scope="col">Naive<br>ReAct</th></tr></thead>
        <tbody>
          <tr v-for="n in bench.grounded.k_values" :key="n">
            <th scope="row">pass<sup>{{ n }}</sup></th><td v-for="side in agents" :key="side">{{ percent(bench[side].pass_power_k[n]) }}</td>
          </tr>
          <tr v-for="[key, label] in metrics" :key="key">
            <th scope="row">{{ label }}</th><td v-for="side in agents" :key="side">{{ key.endsWith('_rate') ? percent(bench[side][key]) : bench[side][key] }}</td>
          </tr>
        </tbody>
      </table>
      <p>{{ t('passᵏ 衡量同一场景连续 k 次全部通过的概率。Naive ReAct 为沙盒模拟基线。', 'passᵏ estimates the probability of passing all k trials. Naive ReAct is a simulated baseline.') }}</p>
    </section>
  </div>
  <div v-if="train" class="workspace">
    <section class="panel report">
      <h2><Activity />{{ train.model }}<span class="tag ml">{{ train.status === '已完成' ? t('已完成', 'Complete') : train.status }}</span></h2>
      <p v-if="train.dtype">{{ train.dtype }} · {{ t('合成对话指令微调，留出评测采用贪心解码。工作台日常对话仍使用规则编译器。', 'Trained on synthetic instructions and evaluated with greedy decoding. The playground uses rules.') }}</p>
      <p v-else>{{ train.notes }}</p>
      <div class="kv mono"><span>GPU</span><em>{{ train.gpu }}</em></div>
      <div class="kv mono"><span>{{ t('样本数', 'Examples') }}</span><em>{{ train.examples }}</em></div>
      <div class="kv mono"><span>{{ t('训练步数', 'Steps') }}</span><em>{{ train.steps }}</em></div>
      <div v-if="train.loss.length" class="kv mono"><span>{{ t('最近一次损失', 'Latest loss') }}</span><em>{{ train.loss.at(-1)!.toFixed(4) }}</em></div>
      <figure v-if="train.loss.length > 1">
        <svg viewBox="-2 -5 704 180" role="img" :aria-label="t('训练损失曲线', 'Training loss')">
          <path v-for="y in [0, 42.5, 85, 127.5, 170]" :key="y" :d="'M0 ' + y + 'h700'" stroke="var(--line)" />
          <polyline :points="curve" fill="none" stroke="var(--mint)" stroke-width="2.5" />
        </svg>
        <figcaption>Loss · {{ train.loss.length }} {{ t('个采样点，按记录顺序排列', 'samples in log order') }}</figcaption>
      </figure>
    </section>
    <section class="panel report">
      <h2>{{ t('模型指标', 'Model metrics') }}</h2>
      <p v-if="!Object.keys(train.metrics ?? {}).length">{{ t('暂无模型评测数据。', 'No evaluation metrics yet.') }}</p>
      <template v-else-if="train.metrics">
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
    <section v-if="pair && train.examples_scored" class="panel report comparisons">
      <div class="tools">
        <h2>{{ t('留出样本对照', 'Held-out examples') }}</h2>
        <div class="tools ml">
          <button :aria-label="t('上一条', 'Previous example')" :disabled="index === 0" @click="index--"><ChevronLeft /></button>
          <span class="mono">{{ index + 1 }} / {{ train.examples_scored.length }}</span>
          <button :aria-label="t('下一条', 'Next example')" :disabled="index + 1 === train.examples_scored.length" @click="index++"><ChevronRight /></button>
        </div>
      </div>
      <p>{{ pair.input }}</p>
      <details>
        <summary>{{ t('规则编译器参考输出', 'Reference from the rule compiler') }}</summary>
        <pre>{{ pair.target }}</pre>
      </details>
      <div class="pair">
        <div v-for="name in models" :key="name">
          <div class="kv">
            <strong>{{ name === 'base' ? 'Base' : 'LoRA' }}</strong>
            <span :class="{ exact: pair[name].ast_exact }">{{ pair[name].ast_exact
              ? t('指令匹配', 'AST match') : pair[name].parsed ? t('指令有差异', 'AST mismatch') : t('解析失败', 'Parse failure') }}</span>
          </div>
          <pre>{{ pair[name].text }}</pre>
        </div>
      </div>
    </section>
    <section v-if="train.business" class="panel report">
      <h2>{{ t('模型业务回放', 'Model replays') }}</h2>
      <p>{{ train.business.paired_cases }} / {{ train.business.total_cases }} {{ t('个场景已配对，每个模型各跑一次。严格通过要求业务断言成立，且全程没有被拒绝的生成。', 'paired cases, one trial per model. Strict passes require the EDD checks to pass with no rejected generations.') }}</p>
      <table>
        <thead><tr><th scope="col">{{ t('场景数', 'Cases') }}</th><th scope="col">Base</th><th scope="col">LoRA</th></tr></thead>
        <tbody>
          <tr v-for="[key, label] in outcomes" :key="key">
            <th scope="row">{{ label }}</th>
            <td>{{ train.business.paired.base[key] }}</td><td>{{ train.business.paired.lora[key] }}</td>
          </tr>
        </tbody>
      </table>
    </section>
  </div>
</template>

<style scoped>
.comparisons pre {
  margin: 0; padding: 12px; border-radius: 8px; background: #0c1016; color: var(--muted);
  max-height: 250px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere;
  font: 12px/1.65 ui-monospace, monospace
}
.comparisons summary { font-size: 13px; color: var(--muted); cursor: pointer }
.comparisons .pair > div { min-width: 0 }
.comparisons .exact { color: var(--mint) }
</style>
