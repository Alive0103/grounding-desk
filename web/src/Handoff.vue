<script setup lang="ts">
import { computed, ref } from 'vue'
import { ArrowLeft, Check, Headset } from '@lucide/vue'
import type { Snapshot, WrapUp } from './api'
import { t } from './locale'

const props = defineProps<{ live: Snapshot; busy: boolean; human: boolean }>()
const emit = defineEmits<{ start: []; wrap: [note: WrapUp]; back: [] }>()
const card = computed(() => props.live.turn?.grounded.whisper_card)
const summary = ref('')
const entities = ref('')

function save() {
  const verified_entities = entities.value.split(/[\s,，、]+/).filter(Boolean)
  emit('wrap', { summary: summary.value.trim(), verified_entities })
}
</script>

<template>
  <div v-if="human" class="pair handoff">
    <div class="panel report">
      <h2><Headset />{{ t('会话交接卡', 'Whisper card') }}</h2>
      <p>{{ live.turn?.text }}</p>
      <template v-if="card">
        <span class="tag mono">{{ card.escalation_code }}</span>
        <p v-for="line in card.three_line_summary" :key="line">{{ line }}</p>
        <div v-if="card.do_not_reask_fields.length" class="notice">
          {{ t('无需再问', 'Do not re-ask') }} · {{ card.do_not_reask_fields.join(' / ') }}
        </div>
        <div v-for="(value, key) in card.verified_slots" :key="key" class="kv mono">
          <span>{{ key }}</span><em>{{ value }}</em>
        </div>
        <p v-for="item in card.unresolved_disagreements" :key="item">{{ item }}</p>
        <p v-for="item in card.pinned_commitments" :key="item.exact_terms">{{ item.exact_terms }}</p>
        <small v-for="item in card.tool_attempts_digest" :key="item" class="command mono">{{ item }}</small>
      </template>
    </div>
    <form class="panel report" @submit.prevent="save">
      <h2>{{ t('处理结果', 'Resolution') }}</h2>
      <p>{{ t('记录处理过程与后续承诺，提交后恢复 AI 服务。', 'Record the outcome and remaining commitments before resuming AI service.') }}</p>
      <label for="summary">{{ t('坐席备注', 'Case notes') }}</label>
      <textarea id="summary" class="composer" v-model="summary" required rows="5" :placeholder="t('坐席备注…', 'Case notes…')"></textarea>
      <label for="entities">{{ t('已核实的单号（选填，用逗号分隔）', 'Verified IDs (optional, comma-separated)') }}</label>
      <input id="entities" class="composer" v-model="entities" placeholder="EXC-2026122791">
      <div class="tools">
        <button type="button" @click="$emit('back')"><ArrowLeft />{{ t('返回对话', 'Back') }}</button>
        <button class="primary ml" :disabled="busy || !summary.trim()"><Check />{{ t('回写并恢复 AI', 'Save & resume AI') }}</button>
      </div>
    </form>
  </div>
  <div v-else class="panel empty">
    <Headset /><h2>{{ t('暂无待处理交接', 'No open handoff') }}</h2>
    <p>{{ t('可在当前会话模拟客户请求转接人工。', 'Simulate an explicit request for a human agent in this session.') }}</p>
    <button class="primary" :disabled="busy" @click="$emit('start')">{{ t('模拟转人工', 'Simulate handoff') }}</button>
  </div>
</template>

<style scoped>
label { margin-bottom: 6px; cursor: text }
input { width: 100%; cursor: text; outline: none }
</style>
