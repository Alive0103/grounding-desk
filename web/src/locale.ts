import { ref, watchEffect } from 'vue'

export const english = ref(localStorage.getItem('language') === 'en')
export const t = (zh: string, en: string) => english.value ? en : zh

watchEffect(() => {
  document.documentElement.lang = t('zh-CN', 'en')
  localStorage.setItem('language', document.documentElement.lang)
})

export const ownerName = (value: string) => ({
  AI_ACTIVE: t('AI 服务中', 'AI active'),
  QUEUING_HUMAN: t('等待人工', 'Queued'),
  HUMAN_ACTIVE: t('人工接管', 'Human active'),
  IDLE_SUSPENDED: t('已暂停', 'Suspended'),
  WRAP_UP: t('收尾中', 'Wrap-up'),
  CLOSED: t('已结束', 'Closed'),
}[value] ?? value)

export const flowName = (id: string) => ({
  return_refund: t('退货退款', 'Return & refund'),
  exchange_item: t('商品换货', 'Exchange'),
  modify_shipping_address: t('收货信息修改', 'Change address'),
  price_protect_check: t('价保退差', 'Price protection'),
  cancel_existing_order: t('取消订单', 'Cancel order'),
  logistics_diagnosis: t('物流诊断', 'Shipment tracking'),
  refund_progress_inquiry: t('退款进度', 'Refund status'),
}[id] ?? id)
