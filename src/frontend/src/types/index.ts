export interface Dog {
  id: string
  name: string
  status: 'online' | 'offline' | 'patrolling' | 'charging' | 'error'
  battery: number
  position: { x: number; y: number; z: number }
  orientation: { yaw: number }
  speed: number
  temperature: number
  gaitType?: number
  ip: string
  lastSeen: string
  currentTask?: string
}

export interface PatrolTask {
  id: string
  name: string
  dogId: string
  dogName: string
  status: 'pending' | 'active' | 'completed' | 'failed' | 'paused'
  waypoints: Waypoint[]
  progress: number
  createdAt: string
  startedAt?: string
  completedAt?: string
}

export interface Waypoint {
  id: string
  index: number
  x: number
  y: number
  yaw: number
  label?: string
}

export interface Alert {
  id: string
  type: 'intrusion' | 'fire' | 'obstacle' | 'system' | 'low_battery' | 'offline'
  level: 'critical' | 'warning' | 'info'
  dogId?: string
  dogName?: string
  message: string
  position?: { x: number; y: number }
  timestamp: string
  acknowledged: boolean
  resolved: boolean
}

export interface User {
  id: string
  username: string
  role: 'admin' | 'operator' | 'viewer'
  lastLogin?: string
}

export interface TelemetryPoint {
  time: number
  value: number
}

export interface SystemStats {
  totalDogs: number
  onlineDogs: number
  activePatrols: number
  activeAlerts: number
}

export interface ThreatArchive {
  threat_id: string
  threat_type: string
  threat_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
  status: string
  detected_by_dog: string
  detected_at: string
  latitude: number | null
  longitude: number | null
  confidence: number
  class_label: string | null
  description: string | null
  image_url: string | null
  resolved_at: string | null
  notes: string | null
}

export interface Detection {
  class_id: number
  class_label: string
  confidence: number
  x_center: number
  y_center: number
  width: number
  height: number
  threat_type?: string
  risk_score?: number
  threat_level?: string
}

/** WS `multimodal_score` 消息体 — 狗端多模态融合节点经 comm_server 推送。
 *  缺失模态对应分值为 null，融合时按归一化权重处理（与后端 fusion_scorer 语义一致）。 */
export type ModalityKey = 'face' | 'body' | 'gait' | 'thermal' | 'dress'

export interface MultimodalScore {
  track_id: string
  timestamp: string
  scores: Partial<Record<ModalityKey, number | null>>
  weights?: Partial<Record<ModalityKey, number>>
  fusion: number
  quality?: { q_face?: number | null; q_gait?: number | null }
  best_match?: { whitelist_id?: string; name?: string; score?: number } | null
  decision?: 'AUTHORIZED' | 'REJECTED' | 'UNKNOWN' | string
}
