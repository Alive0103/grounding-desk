<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { RefreshCw } from '@lucide/vue'
import TrainingPanel from './TrainingPanel.vue'
import { api, type Report, type TrainingReport } from './api'
import { t } from './locale'

const props = defineProps<{ training: boolean }>()
const bench = ref<{ grounded: Report; baseline: Report }>()
const train = ref<TrainingReport>()
const error = ref('')
const busy = ref(false)
const k = ref(1)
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

async function load() {
  error.value = ''
  busy.value = true
  try {
    if (props.training) train.value = await api<TrainingReport>('/training')
    else bench.value = await api<{ grounded: Report; baseline: Report }>('/benchmark')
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
  <TrainingPanel v-if="train" :report="train" />
</template>
