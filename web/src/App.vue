<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { ChartColumn, Cpu, Headset, Languages, MessagesSquare, Plus, TriangleAlert } from '@lucide/vue'
import { api, stream, type Session, type Snapshot, type Stage, type State, type WrapUp } from './api'
import { english, t } from './locale'
import Arena from './Arena.vue'
import Inspector from './Inspector.vue'
import Handoff from './Handoff.vue'
import Reports from './Reports.vue'

const pages = computed(() => [
  [MessagesSquare, t('对话实验室', 'Playground')],
  [Headset, t('人工接管', 'Handoff')],
  [ChartColumn, t('基准评测', 'Benchmarks')],
  [Cpu, t('模型训练', 'Training')],
] as const)
const page = ref(0)
const session = ref<Session>()
const history = ref<Snapshot[]>([])
const position = ref(0)
const live = computed(() => history.value.at(-1)!)
const selected = computed(() => history.value[position.value])
const needsHuman = computed(() => ['HUMAN_ACTIVE', 'QUEUING_HUMAN'].includes(live.value?.state.ownership))
const busy = ref(false)
const pending = ref<Stage[]>([])
const error = ref('')

async function run(task: () => Promise<void>) {
  busy.value = true
  error.value = ''
  pending.value = []
  try {
    await task()
  } catch (err) {
    error.value = String(err)
  } finally {
    busy.value = false
  }
}

function append(snapshot: Snapshot) {
  position.value = history.value.push(snapshot) - 1
}

async function freshSession() {
  session.value = await api<Session>('/sessions', {})
  history.value = [{ state: session.value.state }]
  position.value = 0
}

async function turn(input: object, example = false) {
  if (live.value.example) await freshSession()
  const result = await stream(session.value!.session_id, input, stage => pending.value.push(stage))
  const pressed = live.value.turn?.grounded.buttons.find(button => button.payload === result.text)
  append({ state: result.state, example, turn: result, buttonLabel: pressed?.label })
}

function start(example = false) {
  run(async () => {
    await freshSession()
    page.value = 0
    if (example) await turn({ text: '帮我查下 ORD-883D 的物流，怎么还没到？' }, true)
  })
}

function wrap(note: WrapUp) {
  run(async () => {
    const { state } = await api<{ state: State }>(`/sessions/${session.value!.session_id}/wrap-up`, note)
    append({ state, wrap: note })
    page.value = 0
  })
}

onMounted(() => start(true))
</script>

<template>
  <header>
    <div class="container topbar">
      <div class="brand"><img src="/mark.svg" alt="" width="32">Grounding Desk</div>
      <nav>
        <button v-for="([icon, label], i) in pages" :key="i" :aria-current="page === i ? 'page' : undefined" @click="page = i">
          <component :is="icon" />{{ label }}<span v-if="i === 1 && needsHuman" class="dot"></span>
        </button>
      </nav>
      <span class="environment"><i class="dot"></i>{{ t('本地沙盒', 'Local sandbox') }}</span>
      <button class="lang" @click="english = !english"><Languages />{{ t('EN', '中文') }}</button>
    </div>
  </header>
  <main class="container">
    <div v-if="page < 2" class="heading">
      <h1>{{ page ? pages[1][1] : t('双路对话对比', 'Conversation comparison') }}</h1>
      <span class="session mono" v-if="session">#{{ session.session_id.slice(-8) }}</span>
      <button class="outline ml" :disabled="busy" @click="start()"><Plus />{{ t('新会话', 'New session') }}</button>
    </div>
    <div v-if="error && page < 2" class="error" role="alert">
      <TriangleAlert />{{ error }} · {{ t('请检查本地 API 服务 (8765)。', 'Check the local API on port 8765.') }}
    </div>
    <template v-if="session">
      <div class="workspace" v-show="page === 0">
        <Arena :key="session.session_id" :orders="session.orders" :snapshot="selected" :count="history.length" :busy="busy"
          :replay="position !== history.length - 1" :human="needsHuman" :pending="pending"
          @send="input => run(() => turn(input))" @handoff="page = 1" @latest="position = history.length - 1" />
        <Inspector :snapshot="selected" :length="history.length" v-model="position" />
      </div>
      <Handoff v-if="page === 1" :live="live" :human="needsHuman" :busy="busy"
        @start="run(() => turn({ text: '转人工' }))" @wrap="wrap" @back="page = 0" />
    </template>
    <Reports v-if="page > 1" :key="page" :training="page === 3" />
  </main>
</template>
