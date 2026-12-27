<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Activity, ArrowRight, ArrowUp, Bot, Box, ChevronRight, Headset, PackageOpen, Plus, ReceiptText, ShieldCheck, TriangleAlert, UserRound, X, Zap } from '@lucide/vue'
import type { Session, Snapshot, Stage } from './api'
import { t } from './locale'
import Scenarios from './Scenarios.vue'

const props = defineProps<{
  snapshot: Snapshot
  count: number
  orders: Session['orders']
  pending: Stage[]
  busy: boolean
  replay: boolean
  human: boolean
}>()
const emit = defineEmits<{ send: [data: object]; handoff: []; latest: [] }>()
const turn = computed(() => props.snapshot.turn)
const stages = computed(() => props.busy ? props.pending : turn.value?.timeline)
const examples = computed(() => [
  [t('查物流', 'Track'), '查询 ORD-901A 的物流'],
  [t('退款进度', 'Refund'), '查一下 ORD-502F 的退款进度'],
  [t('申请价保', 'Price match'), '申请 ORD-772B 价保'],
  [t('转人工', 'Handoff'), '转人工'],
])
const draft = ref('')
const burst = ref(false)
const barge = ref(false)
const ordersDialog = ref<HTMLDialogElement>()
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
    <div v-if="replay" class="notice panel">
      {{ t('正在查看历史快照', 'Viewing a past snapshot') }}
      <button class="outline ml" @click="emit('latest')">{{ t('回到最新', 'Go live') }}<ArrowRight /></button>
    </div>
    <div v-else-if="human" class="notice panel">
      {{ t('AI 已暂停，等待坐席处理。', 'AI paused for a human agent.') }}
      <button class="primary ml" @click="emit('handoff')"><Headset />{{ t('查看交接卡', 'Open handoff') }}</button>
    </div>
    <div v-else class="input-box">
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
  </section>
</template>
