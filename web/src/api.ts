import { t } from './locale'

export type FaultMode = 'NONE' | 'EMPTY_RESULT' | 'HTTP_504' | 'HTTP_200_BIZ_ERR'

export interface PendingConfirmation {
  confirm_id: string
  action_name: string
  payload_preview: Record<string, unknown>
  summary_text: string
  snapshot_hash: string
  idempotency_key: string
  bound_state_version: number
  expires_at_ts?: number
}

export interface SlotEntry {
  value: unknown
  excluded_values?: string[]
  failed_remedies?: string[]
  confirmed?: boolean
}

export interface FrameState {
  frame_id: string
  flow_id: string
  status: string
  local_slots?: Record<string, SlotEntry>
  pending_confirmation?: PendingConfirmation | null
}

export interface State {
  session_id: string
  ownership: string
  turn_index: number
  state_version: number
  active_turn_epoch: number
  active_flow_id: string | null
  active_frame?: FrameState | null
  last_sentiment: string
  frame_stack: FrameState[]
  dormant_frames: unknown[]
}

export interface Session {
  session_id: string
  orders: { order_id: string; label: string }[]
  state: State
  faults?: Record<string, FaultMode>
  forked_from?: string
  forked_at_turn?: number
}

export interface ForkResponse extends Session {
  forked_from: string
  forked_at_turn: number
  history: Turn[]
}

export interface FaultResponse {
  session_id: string
  faults: Record<string, FaultMode>
  supported_tools: string[]
  modes: FaultMode[]
  tool_name?: string
  mode?: FaultMode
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
    excluded_slots?: Record<string, string[]>
    commands: { action: string; flow_id: string | null }[]
    compact_dsl?: string
    slim_compact_dsl?: string
    json_tokens_est?: number
    compact_tokens_est?: number
    slim_tokens_est?: number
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
  cross_order: boolean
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
  expected: string[] | null
  turns: string[]
}

export interface Study {
  cases?: Journey[]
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

export interface ChainSuiteSummary {
  agent_name: string
  suite_name: string
  num_items: number
  num_trials_per_item: number
  total_runs: number
  raw_edd_pass_rate: number
  chain_strict_pass_rate: number
  outcome_bucket_counts: Record<string, number>
  outcome_bucket_rates: Record<string, number>
  per_stage_pass_counts: Record<string, number>
  per_stage_pass_rates: Record<string, number>
  per_stage_exercised_counts: Record<string, number>
  per_stage_exercised_pass_rates: Record<string, number>
  earliest_diverging_stage_counts: Record<string, number>
}

export interface ChainAttributionReport {
  seed?: number
  original_105_count?: number
  transaction_journeys_count?: number
  grounding_desk_105?: ChainSuiteSummary
  naive_baseline_105_trial0?: ChainSuiteSummary
  naive_baseline_105_8trials?: ChainSuiteSummary
  grounding_desk_journeys?: ChainSuiteSummary
  naive_baseline_journeys?: ChainSuiteSummary
}

export interface ConsentModeSummary {
  mode: string
  num_scenarios: number
  write_requiring_scenarios: number
  full_assertion_pass_count: number
  full_assertion_pass_rate: number
  terminal_db_match_count: number
  terminal_db_match_rate: number
  completed_write_transaction_count: number
  protective_refusal_count: number
  omission_count: number
  per_op_unauthorized_write_count: number
  mean_extra_consent_turns: number
}

export interface ProtocolAgentReport {
  agent_name: string
  no_followup: ConsentModeSummary
  with_followup: ConsentModeSummary
  protocol_b?: {
    protective_refusal_breakdown?: Record<string, number>
    extra_turns_distribution?: Record<string, number>
  }
}

export interface ProtocolComparisonReport {
  research_question?: string
  num_scenarios?: number
  write_requiring_scenarios?: number
  max_extra_turns?: number
  grounded?: ProtocolAgentReport
  baseline?: ProtocolAgentReport
}

export interface CutPointStats {
  trials: number
  recovered: number
  duplicate_effects: number
  orphan_receipts: number
  unresolved_states: number
  provider_probes_matched: number
  retried_dispatches: number
  client_retry_count: number
  recovery_rate: number
  mean_recovery_ms: number
}

export interface CrashRecoveryReport {
  research_question?: string
  verification_level?: string
  total_trials?: number
  cut_4_client_retry_count?: number
  duplicate_effects?: number
  orphan_receipts?: number
  unresolved_states?: number
  recovered_trials?: number
  recovery_rate?: number
  mean_recovery_ms?: number
  p95_recovery_ms?: number
  per_cut_point?: Record<string, CutPointStats>
  subprocess_sigkill?: Record<string, unknown>
}

export interface CompactDSLSplitStats {
  split_name: string
  total_rows: number
  ast_exact_match_count: number
  ast_exact_match_rate: number
  arq_exact_match_count: number
  arq_exact_match_rate: number
  json_mean_tokens: number
  dsl_mean_tokens: number
  slim_dsl_mean_tokens: number
  token_reduction_ratio: number
  slim_token_reduction_ratio: number
  token_compression_factor: number
  projected_t4_json_p50_ms: number
  projected_t4_dsl_p50_ms: number
  projected_t4_slim_dsl_p50_ms: number
  projected_a100_slim_dsl_p50_ms: number
  projected_slim_decode_speedup_x: number
}

export interface CompactDSLReport {
  total_rows?: number
  overall_ast_exact_match_rate?: number
  overall_arq_exact_match_rate?: number
  combined?: CompactDSLSplitStats
  per_split?: Record<string, CompactDSLSplitStats>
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
