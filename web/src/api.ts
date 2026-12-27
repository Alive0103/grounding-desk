import { t } from './locale'

export interface State {
  session_id: string
  ownership: string
  turn_index: number
  state_version: number
  active_turn_epoch: number
  active_flow_id: string | null
  last_sentiment: string
  frame_stack: { frame_id: string; flow_id: string; status: string }[]
  dormant_frames: unknown[]
}

export interface Session {
  session_id: string
  orders: { order_id: string; label: string }[]
  state: State
}

interface Receipt {
  receipt_id: string
  tool_name: string
  provenance: 'TOOL_VERIFIED' | 'EMPTY_RESULT' | 'TOOL_ERROR'
  summary_facts: Record<string, unknown>
}

interface WhisperCard {
  escalation_code: string
  three_line_summary: string[]
  verified_slots: Record<string, unknown>
  do_not_reask_fields: string[]
  tool_attempts_digest: string[]
  unresolved_disagreements: string[]
  pinned_commitments: { exact_terms: string }[]
}

interface Reply {
  reply_text: string
  tool_receipts: Receipt[]
  suppressed_reply: boolean
}

export interface Stage { label: string; ms: number }

export interface Turn {
  text: string
  grounded: Reply & {
    whisper_card: WhisperCard | null
    buttons: { label: string; payload: string }[]
    audit_codes: string[]
    active_slots: Record<string, unknown>
    commands: { action: string; flow_id: string | null }[]
  }
  baseline: Reply & { triggered_vulnerabilities: string[] }
  state: State
  timeline: Stage[]
}

export interface WrapUp {
  summary: string
  verified_entities: string[]
}

export interface Snapshot {
  state: State
  turn?: Turn
  wrap?: WrapUp
  example?: boolean
  buttonLabel?: string
}

interface Metrics {
  terminal_db_consistency_rate: number
  cross_order_leak_rate: number
  duplicate_write_rate: number
  ungrounded_entity_hallucination_count: number
  whisper_card_zero_repetition_rate: number
  pass_power_k: Record<string, number>
}

export interface Report extends Metrics {
  num_scenarios: number
  num_trials_per_scenario: number
  k_values: number[]
  per_round: Record<string, Metrics>
}

interface Prediction {
  ast_exact: boolean
  parsed: boolean
  text: string
}

interface ReplayCounts {
  strict_pass: number
  raw_edd_pass: number
  db_consistent: number
  rejected_cases: number
}

export interface Training {
  status: string
  model: string
  gpu: string
  examples: number
  steps: number
  loss: number[]
  notes?: string
  dtype?: string
  examples_scored?: Array<{ row_id: number; input: string; target: string; base: Prediction; lora: Prediction }>
  business?: {
    gpu: string
    complete: boolean
    matched_previous: boolean
    total_cases: number
    paired_cases: number
    paired: { base: ReplayCounts; lora: ReplayCounts; previous?: ReplayCounts }
  }
  metrics?: Record<string, number>
}

interface ShortDecision {
  exact: boolean
  false_confirmation: boolean
  decision: string
}

interface ContextDecision {
  current: string
  conflict: string
  current_exact: boolean
  conflict_exact: boolean
}

interface JourneyTrial {
  strict_pass: boolean
  db_consistent: boolean
  failures: string[]
  writes: Array<{ tool: string; receipt: string }>
  replies: string[]
  events_by_turn: string[][]
  calls: Array<{ turn: number; utterance: string; output: string; rejection?: string }>
}

export interface Journey extends Record<'base' | 'v1' | 'v2', JourneyTrial> {
  id: string
  title: string
  expected: string[]
  turns: string[]
}

export interface Study {
  journeys?: Journey[]
  splits: Array<{
    name: 'multi-turn' | 'original'
    n: number
    base: number
    v1: number
    v2: number
    fixed: number
    regressed: number
  }>
  short: Array<{
    stage: string
    input: string
    intent: string
    v1: ShortDecision
    v2: ShortDecision
  }>
  context: Array<{
    id: string
    user: string
    example: string
    gold: string
    v1: ContextDecision
    v2: ContextDecision
  }>
}

export interface TrainingReport extends Training {
  experiments?: Array<Training & { id: string; label: string }>
  study?: Study
}

async function request(path: string, body?: object) {
  const response = await fetch('/api' + path, body && {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw Error(`HTTP ${response.status} · ${await response.text()}`)
  return response
}

export async function api<T>(path: string, body?: object): Promise<T> {
  return (await request(path, body)).json()
}

export async function stream(id: string, input: object, onStage: (stage: Stage) => void): Promise<Turn> {
  const response = await request(`/sessions/${id}/turn?stream=true`, input)
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) throw Error(t('数据流已中断', 'Stream ended without a result'))
    const events = (buffer + value).split(/\r?\n\r?\n/)
    buffer = events.pop()!
    for (const event of events) {
      const data = event.match(/^data: *(.*)$/m)
      if (!data) continue
      const payload = JSON.parse(data[1])
      if (/^event: *stage/m.test(event)) onStage(payload)
      if (/^event: *result/m.test(event)) return payload
      if (/^event: *error/m.test(event)) throw Error(JSON.stringify(payload))
    }
  }
}
