<script setup lang="ts">
import { computed } from 'vue'
import { t } from './locale'

const props = defineProps<{ value: string; exact?: boolean; falseConfirmation?: boolean; reference?: boolean }>()
const decision = computed(() => props.value && JSON.parse(props.value))
const details = (entry: Record<string, unknown>, omit: string[]) => Object.entries(entry)
  .filter(([key, value]) => !omit.includes(key) && value !== null)
  .map(([key, value]) => key + '=' + JSON.stringify(value)).join(' · ')
</script>

<template>
  <div class="decision">
    <strong v-if="falseConfirmation" class="danger">{{ t('误提交易', 'False confirmation') }}</strong>
    <strong v-else-if="!decision" class="mismatch">{{ t('解析失败', 'Parse failure') }}</strong>
    <strong v-else-if="!reference" :class="exact ? 'match' : 'mismatch'">
      {{ exact ? t('匹配', 'Match') : t('不匹配', 'Mismatch') }}
    </strong>
    <template v-if="decision">
      <code v-for="(c, i) in decision.commands" :key="'c' + i">{{ c.action }} {{ details(c, ['action']) }}</code>
      <small v-if="!decision.commands.length">{{ t('无动作', 'No command') }}</small>
      <code v-for="(p, i) in decision.patches" :key="'p' + i" class="patch">{{ p.op }} {{ p.slot_key }}{{ p.value === undefined ? '' : '=' + JSON.stringify(p.value) }} {{ details(p, ['op', 'slot_key', 'value', 'source', 'confidence', 'evidence_span']) }}</code>
    </template>
  </div>
</template>

<style scoped>
.decision { display: grid; gap: 4px; align-content: start; overflow-wrap: anywhere }
strong { font-size: 12px; font-weight: 500 }
.danger { color: #ff998e; font-weight: 650 }
.match { color: var(--mint) }
.mismatch { color: #ffc876 }
code { color: var(--text); font: 12px/1.55 ui-monospace, Menlo, monospace }
.patch { color: var(--purple) }
</style>
