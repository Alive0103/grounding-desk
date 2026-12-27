<script setup lang="ts">
import { ChevronLeft, ChevronRight } from '@lucide/vue'
import { t } from './locale'

defineProps<{ label: string; options: string[] }>()
const index = defineModel<number>({ required: true })
</script>

<template>
  <div class="tools ml picker">
    <button :aria-label="t('上一题', 'Previous case')" :disabled="!index" @click="index--"><ChevronLeft /></button>
    <select v-model="index" :aria-label="label">
      <option v-for="(option, i) in options" :key="i" :value="i">{{ option }}</option>
    </select>
    <button :aria-label="t('下一题', 'Next case')" :disabled="index === options.length - 1" @click="index++"><ChevronRight /></button>
  </div>
</template>

<style scoped>
.picker { max-width: 52%; flex-wrap: nowrap }
select { width: 350px; background: var(--raised); color: var(--text); border: 1px solid var(--line); border-radius: 6px; font: inherit; font-size: 13px; padding: 7px; text-overflow: ellipsis }
@media (max-width: 820px) {
  .picker { max-width: 100%; width: 100% }
  select { flex: 1 }
}
</style>
