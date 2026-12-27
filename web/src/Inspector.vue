<script setup lang="ts">
import { computed, ref } from 'vue'
import { Braces, ChevronLeft, ChevronRight, History, Layers, List } from '@lucide/vue'
import type { Snapshot } from './api'
import { flowName, ownerName, t } from './locale'

const props = defineProps<{ snapshot: Snapshot; length: number }>()
const index = defineModel<number>({ required: true })
const raw = ref(false)
const state = computed(() => props.snapshot.state)
const result = computed(() => props.snapshot.turn?.grounded)
</script>

<template>
  <aside class="panel">
    <h2><Layers />{{ t('状态检查器', 'Inspector') }}
      <button class="ml" :aria-pressed="raw" @click="raw = !raw"><List v-if="raw" /><Braces v-else />{{ raw ? t('分层', 'Layers') : 'JSON' }}</button>
    </h2>
    <pre v-if="raw" class="raw">{{ JSON.stringify(snapshot, null, 2) }}</pre>
    <div v-else class="layers">
      <section>
        <h3><b>L1</b>{{ t('会话归属', 'Ownership') }}<span class="ml status"><i class="dot"></i>{{ ownerName(state.ownership) }}</span></h3>
        <div class="kv mono"><span>version <em>v{{ state.state_version }}</em></span>
          <span>epoch <em>{{ state.active_turn_epoch }}</em></span><em>{{ state.last_sentiment }}</em>
        </div>
      </section>
      <section>
        <h3><b>L2</b>{{ t('任务栈', 'Frame stack') }}<small class="ml">{{ state.frame_stack.length }}</small></h3>
        <div class="kv frame" v-for="frame in state.frame_stack.slice().reverse()" :key="frame.frame_id">
          <strong>{{ flowName(frame.flow_id) }}</strong><small class="mono">{{ frame.status }}</small>
        </div>
        <small v-if="!state.frame_stack.length">{{ t('当前无待办任务', 'No pending tasks') }}</small>
        <small v-if="state.dormant_frames.length">{{ t('休眠', 'Dormant') }} · {{ state.dormant_frames.length }}</small>
      </section>
      <section>
        <h3><b>L3</b>{{ t('指令与槽位', 'Commands & slots') }}</h3>
        <template v-if="result">
          <div class="command mono" v-for="(cmd, i) in result.commands" :key="i">
            {{ cmd.action }}<span v-if="cmd.flow_id"> · {{ flowName(cmd.flow_id) }}</span>
          </div>
          <div class="kv mono" v-for="(value, key) in result.active_slots" :key="key">
            <span>{{ key }}</span><em>{{ value }}</em>
          </div>
        </template>
        <small v-if="!result || !result.commands.length && !Object.keys(result.active_slots).length">{{ t('暂无指令或槽位', 'No commands or slots') }}</small>
      </section>
      <section>
        <h3><b>L4</b>{{ t('本轮回执', 'Turn receipts') }}<small class="ml">{{ result?.tool_receipts.length ?? 0 }}</small></h3>
        <div class="kv mono" v-for="r in result?.tool_receipts" :key="r.receipt_id">
          <span>{{ r.receipt_id }}</span><em :class="r.provenance">{{ r.provenance }}</em>
        </div>
        <small v-if="!result?.tool_receipts.length">{{ t('暂无工具回执', 'No tool receipts') }}</small>
      </section>
    </div>
    <div class="slider">
      <div class="line-title"><History />{{ t('快照回放', 'Time travel') }}
        <span class="ml mono">{{ index }} / {{ length - 1 }}</span>
      </div>
      <div>
        <button :disabled="!index" :aria-label="t('上一帧', 'Previous')" @click="index--"><ChevronLeft /></button>
        <input type="range" min="0" :max="length - 1" v-model.number="index" :aria-label="t('会话快照', 'Snapshot')" :disabled="length === 1">
        <button :disabled="index === length - 1" :aria-label="t('下一帧', 'Next')" @click="index++"><ChevronRight /></button>
      </div>
    </div>
  </aside>
</template>
