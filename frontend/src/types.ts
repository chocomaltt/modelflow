export type FrameworkName = 'tensorflow' | 'pytorch'
export type TaskType = 'binary' | 'multiclass' | 'regression'
export type DatasetKind = 'tabular' | 'image' | 'text'

export interface MFPosition {
  x: number
  y: number
}

export interface MFNode {
  id: string
  type: string
  position: MFPosition
  params: Record<string, unknown>
}

export interface MFEdge {
  id: string
  source: string
  target: string
}

export interface MFGraph {
  version: number
  nodes: MFNode[]
  edges: MFEdge[]
}

export interface ExportSpec {
  format: string
  quantization: string
  options: Record<string, unknown>
}

export interface ParamSchema {
  name: string
  kind:
    | 'int'
    | 'float'
    | 'bool'
    | 'choice'
    | 'int_tuple'
    | 'int_list'
    | 'int_auto'
    | 'multi_choice'
    | 'string'
    | 'object'
    | 'exports'
  default: unknown
  min?: number
  max?: number
  step?: number
  len?: number
  options?: string[]
  options_ref?: string
  help?: string
}

export interface LayerSpec {
  type: string
  category: string
  label: string
  description: string
  inputs: number | 'many'
  frameworks: FrameworkName[]
  params: ParamSchema[]
}

export interface CatalogChoiceItem {
  id: string
  label: string
  frameworks: FrameworkName[]
  params?: ParamSchema[]
}

export interface ExportOptionSchema {
  name: string
  kind: 'bool'
  default: boolean
  for_quantization?: string[]
  help?: string
}

export interface ExportFormatSpec {
  label: string
  file: string
  quantizations: string[]
  description: string
  options: ExportOptionSchema[]
}

export interface FrameworkCapability {
  available: boolean
  version: string | null
  gpus: string[]
  formats: Record<string, string[]>
  error: string | null
}

export interface Catalog {
  layers: LayerSpec[]
  activations: CatalogChoiceItem[]
  output_activations: CatalogChoiceItem[]
  initializers: CatalogChoiceItem[]
  optimizers: CatalogChoiceItem[]
  losses: CatalogChoiceItem[]
  metrics: CatalogChoiceItem[]
  exports: Record<FrameworkName, Record<string, ExportFormatSpec>>
  capabilities: Record<string, FrameworkCapability>
}

export interface DatasetMeta {
  dataset_id: string | null
  name?: string | null
  kind: DatasetKind
  task: TaskType
  input_shape: number[]
  input_dtype: string
  num_classes: number
  class_names: string[]
  n_targets: number
  vocab_size: number
  scale: number
  n_train: number
  n_val: number
  feature_names: string[]
  preprocessing: Record<string, unknown>
  truncated?: boolean
  warnings?: string[]
}

export interface DatasetColumnProfile {
  name: string
  dtype: string
  missing: number
  unique: number
  mean_len: number
}

export interface DatasetProfile {
  kind: 'tabular' | 'text' | 'image_folder' | 'hf_image'
  n_rows: number
  csv_files: string[]
  selected_csv?: string
  columns?: DatasetColumnProfile[]
  suggested_target?: string | null
  suggested_text_col?: string | null
  classes?: string[]
  num_classes?: number
  class_counts?: Record<string, number>
  image_shape?: number[]
  has_splits?: boolean
  truncated?: boolean
  warnings?: string[]
}

export interface DatasetInfo {
  id: string
  name: string
  source: string
  created_at: string
  prepared: boolean
  profile?: DatasetProfile
  meta?: DatasetMeta | null
}

export interface PrepareConfig {
  selected_csv?: string
  target?: string
  features?: string[]
  task?: 'auto' | TaskType
  mode?: 'tabular' | 'text'
  text_column?: string
  val_split?: number
  seed?: number
  image_size?: [number, number]
  grayscale?: boolean
  vocab_size?: number
  max_len?: number
}

export interface DatasetPreview {
  kind: string
  columns?: string[]
  rows?: Record<string, unknown>[]
  samples?: { label: string; data_url: string }[]
}

export interface BuiltinDatasetItem {
  id: string
  name: string
  kind: string
  source_type: string
  repo?: string
}

export interface NodeValidation {
  output_shape: (number | null)[] | null
  params: number
  trainable_params: number
  errors: string[]
  warnings: string[]
}

export interface ValidationResult {
  valid: boolean
  nodes: Record<string, NodeValidation>
  global_errors: string[]
  total_params: number
  trainable_params: number
  topo_order: string[]
  resolved: {
    task?: TaskType
    output_units?: number
    output_activation?: string
    loss?: string
    metrics?: string[]
    framework?: FrameworkName
  }
}

export interface FixOp {
  op:
    | 'set_param'
    | 'insert_after'
    | 'insert_between'
    | 'replace_node'
    | 'remove_node'
    | 'apply_template'
  node_id?: string | null
  source_id?: string | null
  target_id?: string | null
  param?: string | null
  value?: unknown
  layer_type?: string | null
  params?: Record<string, unknown>
  template?: string | null
}

export interface Suggestion {
  id: string
  severity: 'error' | 'warning' | 'tip'
  node_id?: string | null
  message: string
  fix?: FixOp | null
}

export interface NextLayerCandidate {
  type: string
  label: string
  category: string
  reason: string
  params: Record<string, unknown>
}

export interface TemplateMeta {
  name: string
  label: string
  description: string
  kinds: string[]
  tasks: string[]
}

export interface ExportResult {
  format: string
  quantization: string
  file: string
  size_bytes: number
  baseline_size_bytes: number
  metric_name: string | null
  metric_value: number | null
  baseline_metric_value: number | null
  warnings: string[]
  error: string | null
}

export interface ConfusionMatrix {
  labels: string[]
  matrix: number[][]
}

export interface EpochRecord {
  epoch: number
  logs: Record<string, number | null>
}

export interface JobEvent {
  type: 'status' | 'log' | 'batch' | 'epoch' | 'export' | 'done' | 'error' | 'ping'
  scope?: string
  status?: string
  message?: string
  epoch?: number
  batch?: number
  logs?: Record<string, number | null>
  result?: ExportResult
  summary?: {
    metrics: Record<string, number | null>
    exports: ExportResult[]
  }
  traceback?: string
}

export interface JobSummary {
  id: string
  status: string
  framework: FrameworkName
  created_at: string
  error?: string | null
}

export interface JobDetails extends JobSummary {
  eval?: {
    metrics: Record<string, number | null>
    confusion_matrix: ConfusionMatrix | null
  } | null
  history?: {
    epochs: EpochRecord[]
  } | null
  exports: ExportResult[]
  graph?: MFGraph | null
  meta?: DatasetMeta | null
  code: {
    train_py: string | null
    model_def_py: string | null
  }
}

export interface HealthResponse {
  status: string
  capabilities: Record<string, FrameworkCapability>
  gemini_configured: boolean
}

export interface AppSettings {
  kaggleUsername: string
  kaggleKey: string
  geminiKey: string
}

export interface ToastMessage {
  id: string
  kind: 'info' | 'success' | 'warning' | 'error'
  text: string
}

export interface ProjectFile {
  name: string
  graph: MFGraph
}
