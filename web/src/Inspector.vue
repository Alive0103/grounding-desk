<script setup lang="ts">
import { computed, ref } from 'vue'
import { Ban, Braces, ChevronLeft, ChevronRight, GitBranch, History, Layers, List, Lock } from '@lucide/vue'
import type { PendingConfirmation, Snapshot } from './api'
import { flowName, ownerName, t } from './locale'

const props = defineProps<{ snapshot: Snapshot; length: number; busy?: boolean }>()
const emit = defineEmits<{ fork: [] }>()
const index = defineModel<number>({ required: true })
const raw = ref(false)
const state = computed(() => props.snapshot.state)
const result = computed(() => props.snapshot.turn?.grounded)

const pendingConfirm = computed<PendingConfirmation | null>(() => {
  if (state.value.active_frame?.pending_confirmation) return state.value.active_frame.pending_confirmation
  for (let i = state.value.frame_stack.length - 1; i >= 0; i--) {
    const pc = state.value.frame_stack[i].pending_confirmation
    if (pc) return pc
  }
  return null
})

const excludedPills = computed(() => {
  const merged = new Map<string, Set<string>>()
  const fromTurn = result.value?.excluded_slots ?? {}
  for (const [key, vals] of Object.entries(fromTurn)) {
    if (!vals?.length) continue
    const bucket = merged.get(key) ?? new Set<string>()
    vals.forEach(v => bucket.add(String(v)))
    merged.set(key, bucket)
  }
  const activeSlots = state.value.active_frame?.local_slots ?? state.value.frame_stack.at(-1)?.local_slots ?? {}
  for (const [key, entry] of Object.entries(activeSlots)) {
    if (!entry?.excluded_values?.length) continue
    const bucket = merged.get(key) ?? new Set<string>()
    entry.excluded_values.forEach(v => bucket.add(String(v)))
    merged.set(key, bucket)
  }
  const list: Array<{ key: string; value: string }> = []
  for (const [key, vals] of merged.entries()) {
    for (const value of vals) list.push({ key, value })
  }
  return list
})

const wireDisplay = computed(() => {
  const r = result.value
  if (!r?.compact_dsl) return null
  const wire = r.slim_compact_dsl || r.compact_dsl
  const compactTok = r.slim_tokens_est ?? r.compact_tokens_est ?? 0
  const jsonTok = r.json_tokens_est ?? 0
  const ratio = compactTok > 0 && jsonTok > 0 ? (jsonTok / compactTok).toFixed(1) : null
  return { wire, fullWire: r.compact_dsl, compactTok, jsonTok, ratio }
})

const hasL3Content = computed(() => Boolean(
  result.value?.commands.length ||
  (result.value && Object.keys(result.value.active_slots).length) ||
  wireDisplay.value ||
  pendingConfirm.value ||
  excludedPills.value.length,
))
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
        <div v-if="wireDisplay" class="wire-card">
          <div class="wire-head">
            <span class="wire-title mono">Compact Wire DSL</span>
            <span class="wire-badge mono" v-if="wireDisplay.jsonTok">
              ~{{ wireDisplay.compactTok }} tok {{ t('对比', 'vs') }} ~{{ wireDisplay.jsonTok }} tok JSON
              <template v-if="wireDisplay.ratio">({{ wireDisplay.ratio }}×)</template>
            </span>
          </div>
          <code class="wire-code mono" :title="wireDisplay.fullWire">{{ wireDisplay.fullWire }}</code>
        </div>
        <template v-if="result">
          <div class="command mono" v-for="(cmd, i) in result.commands" :key="i">
            {{ cmd.action }}<span v-if="cmd.flow_id"> · {{ flowName(cmd.flow_id) }}</span>
          </div>
          <div class="kv mono" v-for="(value, key) in result.active_slots" :key="key">
            <span>{{ key }}</span><em>{{ value }}</em>
          </div>
        </template>
        <div v-if="excludedPills.length" class="excluded-list">
          <span v-for="item in excludedPills" :key="item.key + ':' + item.value" class="excl-pill mono"
            :title="t('负向排除槽位约束', 'Negative excluded slot constraint')">
            <Ban />{{ item.key }} ≠ {{ item.value }}
          </span>
        </div>
        <div v-if="pendingConfirm" class="confirm-lock mono">
          <div class="lock-head">
            <Lock /><strong>2PC Lock · {{ pendingConfirm.action_name }}</strong>
            <span class="ml">v{{ pendingConfirm.bound_state_version }}</span>
          </div>
          <div class="kv">
            <span>snapshot_hash</span>
            <em class="hash">#{{ pendingConfirm.snapshot_hash }}</em>
          </div>
        </div>
        <small v-if="!hasL3Content">{{ t('暂无指令或槽位', 'No commands or slots') }}</small>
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
      <button v-if="index < length - 1" class="fork-btn" :disabled="busy" @click="emit('fork')">
        <GitBranch />{{ t('从该快照分叉试探', 'Fork from here') }}
      </button>
    </div>
  </aside>
</template>

<style scoped>
.wire-card {
  background: #0d141c;
  border: 1px solid #243642;
  border-radius: 7px;
  padding: 9px 10px;
  margin-bottom: 10px;
}
.wire-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.wire-title {
  font-size: 11px;
  color: var(--muted);
  font-weight: 600;
}
.wire-badge {
  font-size: 11px;
  color: var(--mint);
  background: #132e2b;
  border: 1px solid #24534b;
  border-radius: 4px;
  padding: 1px 6px;
}
.wire-code {
  display: block;
  font-size: 11.5px;
  line-height: 1.5;
  color: #dbe7f3;
  overflow-wrap: anywhere;
}
.excluded-list {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 9px;
}
.excl-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  color: #ffb899;
  background: #2b1d1c;
  border: 1px solid #5c3734;
  border-radius: 5px;
  padding: 2px 7px;
}
.excl-pill svg {
  width: 12px;
  height: 12px;
}
.confirm-lock {
  margin-top: 10px;
  padding: 8px 10px;
  border-radius: 7px;
  background: #132524;
  border: 1px solid #2a554e;
  font-size: 11.5px;
}
.lock-head {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--mint);
}
.lock-head svg {
  width: 13px;
  height: 13px;
}
.hash {
  color: var(--mint);
  letter-spacing: 0.3px;
}
.fork-btn {
  width: 100%;
  margin-top: 11px;
  padding: 7px 12px;
  background: #14322e;
  border: 1px solid #2a6359;
  color: var(--mint);
  font-weight: 600;
}
.fork-btn:hover:not(:disabled) {
  background: #1a403a;
  border-color: var(--mint);
  color: #b4fff0;
}
</style>
