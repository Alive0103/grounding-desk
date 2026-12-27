<script setup lang="ts">
import { computed, ref } from 'vue'
import { ArrowLeftRight, BadgePercent, CircleX, Headset, LayoutGrid, MapPin, PackageSearch, RotateCcw, Timer, X, Zap } from '@lucide/vue'
import { t } from './locale'

const props = defineProps<{ busy: boolean; editingAddress: boolean }>()
const emit = defineEmits<{ choose: [text: string, barge: boolean] }>()
const dialog = ref<HTMLDialogElement>()
const address = '请把 ORD-610E 改地址改到杭州市西湖区文三路10号'
const interrupt = '等等先别改耳机，帮我查下冲锋衣 ORD-883D 物流到哪个中转场了'
const scenarios = computed(() => [
  [PackageSearch, t('物流路由', 'Shipment route'), t('查首末站和途经节点数', 'Inspect the first and last stops'), '查一下 ORD-901A 物流路由首末节点'],
  [Timer, t('退款进度', 'Refund status'), t('核对延迟天数，再决定是否催办', 'Review the delay before expediting'), '查一下 ORD-502F 的退款进度'],
  [MapPin, t('修改地址', 'Change address'), t('检查地址和费用，确认或放弃', 'Review the address and fee'), address],
  [BadgePercent, t('价保退差', 'Price protection'), t('核对卫衣差价，再提交申请', 'Review the price difference'), '申请 ORD-772B 价保'],
  [RotateCcw, t('退货取件', 'Return & pickup'), t('核实运费、退款额和取件时间', 'Check costs, refund and pickup time'), '把 ORD-901A 开胶退货退款，顺丰下午上门取件'],
  [ArrowLeftRight, t('换货', 'Exchange'), t('核对 44 码库存和换货规格', 'Check stock for size 44'), '把 ORD-901A 换货成 RUN_BLK_44'],
  [CircleX, t('取消订单', 'Cancel order'), t('核对未发货耳机订单，再确认取消', 'Review the unshipped order first'), '取消订单 ORD-610E'],
  [Headset, t('锁定库存', 'Locked stock'), t('申请 43 码换货，查看人工交接卡', 'Request size 43 and inspect the handoff'), '把 ORD-901A 换货成 RUN_BLK_43'],
  [Zap, t('中途打断', 'Barge in'), props.editingAddress
    ? t('打断改址，切换到冲锋衣物流', 'Switch the draft to a tracking query')
    : t('先发送改址，待确认时选「打断查物流」', 'Send the edit, then select “Interrupt & track”'),
    props.editingAddress ? interrupt : address],
] as const)

function select(text: string) {
  dialog.value!.close()
  emit('choose', text, text === interrupt)
}
</script>

<template>
  <button class="library" :disabled="busy" @click="dialog!.showModal()"><LayoutGrid />{{ t('场景库', 'Scenarios') }}</button>
  <button v-if="editingAddress" class="interrupt" :disabled="busy" @click="emit('choose', interrupt, true)">
    <Zap />{{ t('打断查物流', 'Interrupt & track') }}
  </button>
  <dialog ref="dialog" class="scenarios" :aria-label="t('场景库', 'Scenarios')">
    <h2>{{ t('沙盒场景库', 'Sandbox scenarios') }}<button class="ml" @click="dialog!.close()" :aria-label="t('关闭', 'Close')"><X /></button></h2>
    <p>{{ t('选择场景只会填入草稿。请逐轮发送、核对和确认。新会话可重置订单。', 'Choose a draft, then send and review each turn yourself. Start a new session to reset the orders.') }}</p>
    <div>
      <button v-for="[icon, label, hint, text] in scenarios" :key="label" @click="select(text)">
        <strong><component :is="icon" />{{ label }}</strong><small>{{ hint }}</small>
      </button>
    </div>
  </dialog>
</template>

<style scoped>
.quick .library { color: var(--mint); border-color: #29594e; background: #12302c }
.quick .interrupt { color: #ffcc8e; border-color: #725231 }
.scenarios { width: min(94vw, 750px) }
.scenarios div { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 191px), 1fr)); gap: 9px }
.scenarios div button { display: block; text-align: left; padding: 15px; border: 1px solid var(--line); background: #10151c }
.scenarios div button:hover { border-color: var(--mint) }
strong { display: flex; align-items: center; gap: 9px; margin-bottom: 7px; color: var(--fg); font-size: 14px }
strong svg { color: var(--mint) }
</style>
