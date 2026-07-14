import api from '@/composables/useApi'
import type { Dog, PatrolTask, Waypoint, Alert, ThreatArchive } from '@/types'

// ── Dogs ──

export async function fetchDogs(): Promise<Dog[]> {
  const res = await api.get('/dogs')
  return res.data.map(mapDogFromApi)
}

export async function createDog(data: { name: string; serial_number?: string; ip_address?: string }) {
  const res = await api.post('/dogs', data)
  return mapDogFromApi(res.data)
}

export async function updateDog(id: string, data: Partial<{ name: string; status: string; ip_address: string }>) {
  const res = await api.put(`/dogs/${id}`, data)
  return mapDogFromApi(res.data)
}

export async function deleteDog(id: string) {
  await api.delete(`/dogs/${id}`)
}

function mapDogFromApi(d: any): Dog {
  const statusMap: Record<string, Dog['status']> = {
    ONLINE: 'online',
    OFFLINE: 'offline',
    MAINTENANCE: 'error',
    EMERGENCY: 'error',
  }
  return {
    id: d.id,
    name: d.name,
    status: statusMap[d.status] || 'offline',
    battery: 0,
    position: { x: 0, y: 0, z: 0 },
    orientation: { yaw: 0 },
    speed: 0,
    temperature: 0,
    ip: d.ip_address || '',
    lastSeen: d.last_heartbeat || d.created_at || new Date().toISOString(),
  }
}

// ── Patrols ──

export async function fetchPatrols(): Promise<PatrolTask[]> {
  const res = await api.get('/patrols')
  return res.data.map(mapPatrolFromApi)
}

export async function fetchPatrol(id: string): Promise<PatrolTask> {
  const res = await api.get(`/patrols/${id}`)
  return mapPatrolFromApi(res.data)
}

export async function createPatrol(data: {
  task_name: string
  description?: string
  assigned_dog_id?: string
  waypoints: Array<{ sequence_order: number; latitude: number; longitude: number; action_type?: string }>
}) {
  const res = await api.post('/patrols', data)
  return mapPatrolFromApi(res.data)
}

export async function updatePatrol(
  id: string,
  data: {
    task_name?: string
    description?: string
    status?: string
    assigned_dog_id?: string | null
    waypoints?: Array<{ sequence_order: number; latitude: number; longitude: number; action_type?: string }>
  },
) {
  const res = await api.put(`/patrols/${id}`, data)
  return mapPatrolFromApi(res.data)
}

export async function deletePatrol(id: string) {
  await api.delete(`/patrols/${id}`)
}

export async function deployPatrol(id: string) {
  const res = await api.post(`/patrols/${id}/deploy`)
  return mapPatrolFromApi(res.data)
}

export async function cancelPatrol(id: string) {
  const res = await api.post(`/patrols/${id}/cancel`)
  return mapPatrolFromApi(res.data)
}

function mapPatrolFromApi(p: any): PatrolTask {
  const statusMap: Record<string, PatrolTask['status']> = {
    DRAFT: 'pending',
    SAVED: 'pending',
    DEPLOYED: 'active',
    EXECUTING: 'active',
    COMPLETED: 'completed',
    CANCELLED: 'failed',
    ABORTED: 'failed',
  }
  return {
    id: p.task_id,
    name: p.task_name,
    dogId: p.assigned_dog_id || '',
    dogName: '',
    status: statusMap[p.status] || 'pending',
    waypoints: (p.waypoints || []).map(mapWaypointFromApi),
    progress: p.progress || 0,
    createdAt: p.created_at,
    startedAt: p.started_at,
    completedAt: p.completed_at,
  }
}

function mapWaypointFromApi(w: any): Waypoint {
  return {
    id: w.waypoint_id,
    index: w.sequence_order,
    x: Number(w.longitude),
    y: Number(w.latitude),
    yaw: Number(w.heading_deg || 0),
    label: w.action_type,
  }
}

// ── Alerts / Threats ──

export async function fetchAlerts(params?: { status?: string; level?: string; limit?: number }): Promise<Alert[]> {
  const res = await api.get('/threats/alerts', { params })
  return res.data.map(mapAlertFromApi)
}

export async function alertAction(alertId: string, action: 'acknowledge' | 'resolve' | 'dismiss') {
  const res = await api.post(`/threats/alerts/${alertId}/action`, { action })
  return mapAlertFromApi(res.data)
}

export async function fetchAlertStats() {
  const res = await api.get('/threats/alerts/stats')
  return res.data
}

function mapAlertFromApi(a: any): Alert {
  const levelMap: Record<string, Alert['level']> = {
    LOW: 'info',
    MEDIUM: 'warning',
    HIGH: 'warning',
    CRITICAL: 'critical',
  }
  // Infer alert type from message content
  const msg = (a.message || '').toLowerCase()
  let alertType: Alert['type'] = 'system'
  if (msg.includes('入侵') || msg.includes('intrusion')) alertType = 'intrusion'
  else if (msg.includes('火') || msg.includes('fire') || msg.includes('smoke')) alertType = 'fire'
  else if (msg.includes('障碍') || msg.includes('obstacle')) alertType = 'obstacle'
  else if (msg.includes('电量') || msg.includes('battery') || msg.includes('low_battery')) alertType = 'low_battery'
  else if (msg.includes('离线') || msg.includes('offline')) alertType = 'offline'

  return {
    id: a.alert_id,
    type: alertType,
    level: levelMap[a.alert_level] || 'info',
    dogId: a.dog_id || undefined,
    message: a.message,
    timestamp: a.created_at,
    acknowledged: !!a.acknowledged_at,
    resolved: !!a.resolved_at || a.status === 'RESOLVED' || a.status === 'DISMISSED',
  }
}

// ── Settings ──

export async function fetchParams(section?: string) {
  const res = await api.get('/settings/params', { params: { section } })
  return res.data
}

export async function updateParam(key: string, value: any, description?: string) {
  const res = await api.put(`/settings/params/${key}`, { param_value: value, description })
  return res.data
}

export async function fetchUsers() {
  const res = await api.get('/settings/users')
  return res.data
}

// ── Threat Marks (map markers) ──

export interface ThreatMark {
  mark_id: string
  mark_type: string
  priority: number
  latitude: number
  longitude: number
  radius_meters: number
  created_by: string
  created_at: string
  expires_at: string | null
  notes: string | null
}

export async function fetchThreatMarks(markType?: string): Promise<ThreatMark[]> {
  const res = await api.get('/threats/marks', { params: markType ? { mark_type: markType } : {} })
  return res.data
}

export async function createThreatMark(data: {
  mark_type: string
  latitude: number
  longitude: number
  radius_meters?: number
  priority?: number
  notes?: string
}) {
  const res = await api.post('/threats/marks', data)
  return res.data
}

export async function updateThreatMark(id: string, data: Partial<ThreatMark>) {
  const res = await api.put(`/threats/marks/${id}`, data)
  return res.data
}

export async function deleteThreatMark(id: string) {
  await api.delete(`/threats/marks/${id}`)
}

// ── Threat Archive ──

export async function fetchThreatArchive(params?: {
  status?: string
  level?: string
  limit?: number
}): Promise<ThreatArchive[]> {
  const res = await api.get('/threats/archive', { params })
  return res.data
}

export async function fetchThreatDetail(threatId: string): Promise<ThreatArchive> {
  const res = await api.get(`/threats/archive/${threatId}`)
  return res.data
}
