<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Activity, ArrowRight, ArrowUp, Bot, Box, Bug, ChevronRight, GitBranch, Headset, PackageOpen, Plus, ReceiptText, RotateCcw, ShieldCheck, TriangleAlert, UserRound, X, Zap } from '@lucide/vue'
import type { FaultMode, Session, Snapshot, Stage } from './api'
import { t } from './locale'
import Scenarios from './Scenarios.vue'

const props = defineProps<{
  snapshot: Snapshot
  count: number
  orders: Session['orders']
  faults: Record<string, FaultMode>
  pending: Stage[]
  busy: boolean
  replay: boolean
  human: boolean
}>()
const emit = defineEmits<{
  send: [data: object]
  handoff: []
  latest: []
  fork: []
  fault: [toolName: string, mode: FaultMode]
}>()
const turn = computed(() => props.snapshot.turn)
const stages = computed(() => props.busy ? props.pending : turn.value?.timeline)
const examples = computed(() => [
  [t('查物流', 'Track'), '查询 ORD-901A 的物流'],
  [t('退款进度', 'Refund'), '查一下 ORD-502F 的退款进度'],
  [t('申请价保', 'Price match'), '申请 ORD-772B 价保'],
  [t('转人工', 'Handoff'), '转人工'],
])
const faultModes: Array<{ mode: FaultMode; zh: string; en: string }> = [
  { mode: 'NONE', zh: '正常', en: 'NONE' },
  { mode: 'EMPTY_RESULT', zh: '空集 []', en: 'EMPTY' },
  { mode: 'HTTP_504', zh: '504 超时', en: '504' },
  { mode: 'HTTP_200_BIZ_ERR', zh: '200 脏包', en: '200_ERR' },
]
const faultTools = computed(() => [
  ['query_refund_progress', t('退款进度查询', 'Refund progress'), t('空集/脏包下对比诚实告知 vs 伪造 RF- 单号', 'Compare honest empty notice vs fabricated RF- ID')],
  ['list_user_orders', t('用户订单列表', 'Order list'), t('注入订单列表为空或网关超时', 'Simulate empty order list or gateway timeout')],
  ['diagnose_logistics', t('物流路由诊断', 'Logistics diagnosis'), t('模拟干线路由子系统静默降级', 'Simulate silent downstream shard degradation')],
  ['execute_refund', t('执行退款写入', 'Execute refund'), t('验证写接口 504 时绝不虚报退款成功', 'Block unverified refund claim on 504 timeout')],
  ['modify_shipping_address', t('修改收货地址', 'Modify address'), t('验证改址超时保护原收货城市不变', 'Preserve original shipping city on timeout')],
  ['claim_price_protection', t('价保退差结算', 'Price protection'), t('拦截 HTTP 200 静默业务报错防虚假退差', 'Block false settlement claim on silent 200 error')],
] as const)

const activeFaultEntries = computed(() =>
  Object.entries(props.faults).filter(([, mode]) => mode && mode !== 'NONE'),
)

const draft = ref('')
const burst = ref(false)
const barge = ref(false)
const ordersDialog = ref<HTMLDialogElement>()
const faultsDialog = ref<HTMLDialogElement>()
const input = ref<HTMLTextAreaElement>()
const lines = computed(() => draft.value.split('\n').map(line => line.trim()).filter(Boolean))

function submit() {
  if (burst.value) {
    emit('send', { text: lines.value.at(-1), packets: lines.value.slice(0, -1), barge_in: barge.value })
  } else {
    emit('send', { text: draft.value.trim() })
  }
}

function enter(e: KeyboardEvent) {
  if (e.shiftKey || e.isComposing || burst.value) return
  e.preventDefault()
  if (draft.value.trim()) submit()
}

function chooseScenario(text: string, interrupt: boolean) {
  draft.value = text
  burst.value = barge.value = interrupt
  input.value!.focus()
}

function chooseOrder(id: string) {
  draft.value += ' ' + id + ' '
  ordersDialog.value!.close()
  input.value!.focus()
}

function currentFault(tool: string): FaultMode {
  return props.faults[tool] ?? 'NONE'
}

function clearAllFaults() {
  for (const [tool] of activeFaultEntries.value) {
    emit('fault', tool, 'NONE')
  }
}

watch(() => props.count, () => {
  draft.value = ''
  burst.value = barge.value = false
})
</script>

<template>
  <section class="arena">
    <div v-if="turn" aria-live="polite" class="exchange" :key="snapshot.state.state_version">
      <div class="request">
        <span class="avatar"><UserRound /></span>
        <strong>{{ snapshot.buttonLabel ?? turn.text }}</strong>
        <small v-if="snapshot.example" class="tag" :title="t('发送消息后自动开始新会话', 'Your first message starts a fresh session')">{{ t('独立示例', 'Demo') }}</small>
        <small class="mono ml">T{{ String(snapshot.state.turn_index).padStart(2, '0') }}</small>
      </div>
      <div class="pair">
        <article v-for="side in (['grounded', 'baseline'] as const)" :key="side" :class="['response', side]">
          <h2><span class="avatar"><ShieldCheck v-if="side === 'grounded'" /><Bot v-else /></span>
            {{ side === 'grounded' ? 'Grounding Desk' : 'Naive ReAct' }}
            <small class="tag ml">{{ side === 'grounded' ? t('运行时', 'Runtime') : t('模拟基线', 'Simulated') }}</small>
          </h2>
          <p class="answer">{{ turn[side].reply_text || t('本轮未发送 AI 消息', 'AI response suppressed') }}</p>
          <div v-if="side === 'grounded' && !replay && !human" class="actions">
            <button v-for="b in turn.grounded.buttons" :key="b.payload" class="outline" :disabled="busy"
              @click="emit('send', { text: b.payload, modality: 'BUTTON' })">{{ b.label }}</button>
          </div>
          <small v-for="warning in (side === 'grounded' ? turn.grounded.audit_codes : turn.baseline.triggered_vulnerabilities)"
            :key="warning" class="warning mono"><TriangleAlert />{{ warning }}</small>
          <div class="receipts">
            <details v-for="r in turn[side].tool_receipts" :key="r.receipt_id">
              <summary>
                <ReceiptText /><span class="mono">{{ r.tool_name }}</span>
                <span :class="['dot', r.provenance]" :title="r.provenance"></span><ChevronRight class="caret" />
              </summary>
              <small>{{ r.receipt_id }} · {{ r.provenance }}</small>
              <pre>{{ JSON.stringify(r.summary_facts, null, 2) }}</pre>
            </details>
            <small v-if="!turn[side].tool_receipts.length">{{ t('本轮无工具回执', 'No tool receipts') }}</small>
          </div>
        </article>
      </div>
    </div>
    <div v-else class="empty panel">
      <ShieldCheck v-if="snapshot.wrap" /><Box v-else />
      <h2>{{ snapshot.wrap ? t('人工处理结果已回写', 'Case notes saved') : t('会话起点', 'Start of session') }}</h2>
      <p>{{ snapshot.wrap?.summary || t('选择下方示例或输入消息，比较两种客服策略。', 'Select a sample or send a message to compare the two agents.') }}</p>
      <button v-if="snapshot.wrap?.verified_entities.length && !replay" class="outline" :disabled="busy"
        @click="emit('send', { text: '刚才专员给我的单号是多少？' })">{{ t('向 AI 核对专员单号', 'Ask AI for the verified ID') }}<ArrowRight /></button>
    </div>
    <section v-if="busy || stages?.length" class="timeline panel" aria-live="polite">
      <div class="line-title"><Activity />{{ busy ? t('执行中…', 'Running…') : t('执行轨迹', 'Execution trace') }}</div>
      <ol>
        <li v-for="(s, i) in stages" :key="i">
          <strong>{{ s.label }}</strong><small class="mono">{{ +s.ms.toFixed(2) }} ms</small>
        </li>
      </ol>
    </section>
    <div v-if="replay" class="notice panel replay-bar">
      <span>{{ t('正在查看历史快照', 'Viewing a past snapshot') }}</span>
      <div class="tools ml">
        <button class="fork-inline" :disabled="busy" @click="emit('fork')">
          <GitBranch />{{ t('从该快照分叉试探', 'Fork from here') }}
        </button>
        <button class="outline" @click="emit('latest')">{{ t('回到最新', 'Go live') }}<ArrowRight /></button>
      </div>
    </div>
    <div v-else-if="human" class="notice panel">
      {{ t('AI 已暂停，等待坐席处理。', 'AI paused for a human agent.') }}
      <button class="primary ml" @click="emit('handoff')"><Headset />{{ t('查看交接卡', 'Open handoff') }}</button>
    </div>
    <div v-else class="input-box">
      <div v-if="activeFaultEntries.length" class="fault-strip">
        <Bug /><strong>{{ t('已注入故障', 'Active chaos faults') }}:</strong>
        <button v-for="[tool, mode] in activeFaultEntries" :key="tool" type="button" class="fault-chip mono"
          :title="t('点击移除该故障', 'Click to clear fault')" @click="emit('fault', tool, 'NONE')">
          {{ tool }}={{ mode }} <X />
        </button>
      </div>
      <div class="quick">
        <Scenarios :busy="busy" :editing-address="snapshot.state.active_flow_id === 'modify_shipping_address'" @choose="chooseScenario" />
        <button v-for="[label, text] in examples" :key="text" :disabled="busy" :title="text"
          @click="emit('send', { text })">{{ label }}</button>
      </div>
      <form class="composer" @submit.prevent="submit">
        <textarea ref="input" v-model="draft" :rows="burst ? 4 : 2" :disabled="busy" @keydown.enter="enter"
          :aria-label="t('用户消息', 'Customer message')"
          :placeholder="burst ? t('每行一条消息，按顺序聚合…', 'One packet per line, in arrival order…') : t('输入客户消息，Enter 发送，Shift + Enter 换行…', 'Message in Chinese · Enter to send, Shift + Enter for a new line…')"></textarea>
        <div class="tools">
          <button type="button" @click="ordersDialog!.showModal()"><PackageOpen />{{ t('沙盒订单', 'Orders') }}</button>
          <button type="button" :aria-pressed="activeFaultEntries.length > 0" @click="faultsDialog!.showModal()">
            <Bug />{{ t('故障注入', 'Faults') }}<span v-if="activeFaultEntries.length" class="mono">({{ activeFaultEntries.length }})</span>
          </button>
          <button type="button" :aria-pressed="burst" @click="burst = !burst"><Zap />{{ t('连发模拟', 'Burst') }}</button>
          <label v-if="burst"><input type="checkbox" v-model="barge">{{ t('中途打断', 'Barge in') }}</label>
          <button class="primary ml" :disabled="!draft.trim() || busy">{{ t('发送', 'Send') }}<ArrowUp /></button>
        </div>
      </form>
    </div>
    <dialog ref="ordersDialog" :aria-label="t('沙盒订单', 'Sandbox orders')">
      <h2>{{ t('沙盒订单', 'Sandbox orders') }}<button class="ml" @click="ordersDialog!.close()" :aria-label="t('关闭', 'Close')"><X /></button></h2>
      <p>{{ t('选择商品，将订单号插入消息。', 'Choose an order to insert its ID.') }}</p>
      <button class="order" v-for="order in orders" :key="order.order_id" @click="chooseOrder(order.order_id)">
        <span class="mono">{{ order.order_id }}</span>{{ order.label }}<Plus class="ml" />
      </button>
    </dialog>
    <dialog ref="faultsDialog" class="faults-dialog" :aria-label="t('沙盒混沌故障注入', 'Sandbox chaos fault injection')">
      <h2>
        <Bug />{{ t('沙盒混沌故障注入', 'Chaos fault injection') }}
        <button v-if="activeFaultEntries.length" type="button" class="outline ml" @click="clearAllFaults">
          <RotateCcw />{{ t('全部清除', 'Reset all') }}
        </button>
        <button :class="{ ml: !activeFaultEntries.length }" @click="faultsDialog!.close()" :aria-label="t('关闭', 'Close')"><X /></button>
      </h2>
      <p>{{ t(
        '同时向 Grounding Desk 与 Naive ReAct 的底层沙盒数据库注入相同故障，实时对比确定性安全降级与幻觉编造（如伪造 RF- 退款单号）。',
        'Applies identical chaos faults to both Grounding Desk and Naive ReAct databases so you can compare honest fail-safe grounding vs hallucinated RF- IDs live.',
      ) }}</p>
      <div class="fault-rows">
        <div v-for="[tool, title, hint] in faultTools" :key="tool" class="fault-row">
          <div class="fault-meta">
            <strong>{{ title }} <span class="mono">{{ tool }}</span></strong>
            <small>{{ hint }}</small>
          </div>
          <div class="fault-modes" role="group" :aria-label="tool">
            <button v-for="m in faultModes" :key="m.mode" type="button" class="mono"
              :aria-pressed="currentFault(tool) === m.mode"
              :disabled="busy"
              @click="emit('fault', tool, m.mode)">
              {{ t(m.zh, m.en) }}
            </button>
          </div>
        </div>
      </div>
    </dialog>
  </section>
</template>

<style scoped>
.replay-bar {
  flex-wrap: wrap;
}
.fork-inline {
  background: #14322e;
  border: 1px solid #2b665b;
  color: var(--mint);
  font-weight: 600;
}
.fork-inline:hover:not(:disabled) {
  background: #1b423c;
  border-color: var(--mint);
}
.fault-strip {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
  margin-bottom: 9px;
  padding: 7px 11px;
  border-radius: 8px;
  background: #271b1c;
  border: 1px solid #593336;
  color: #ffb8a8;
  font-size: 12px;
}
.fault-strip > svg {
  width: 14px;
  height: 14px;
}
.fault-chip {
  padding: 2px 8px;
  border-radius: 5px;
  background: #392225;
  border: 1px solid #6e3e43;
  color: #ffd0c7;
  font-size: 11.5px;
}
.fault-chip svg {
  width: 12px;
  height: 12px;
}
.faults-dialog {
  width: min(94vw, 680px);
}
.fault-rows {
  display: grid;
  gap: 10px;
}
.fault-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding: 11px 13px;
  border-radius: 9px;
  background: #0f151d;
  border: 1px solid var(--line);
}
.fault-meta {
  display: grid;
  gap: 3px;
}
.fault-meta strong {
  font-size: 13.5px;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.fault-meta strong span {
  font-size: 11.5px;
  color: var(--mint);
  font-weight: 500;
}
.fault-modes {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}
.fault-modes button {
  padding: 5px 9px;
  font-size: 11.5px;
  border: 1px solid var(--line);
  background: #161e27;
}
.fault-modes button[aria-pressed=true] {
  border-color: var(--mint);
  background: #153531;
  color: var(--mint);
}
</style>
