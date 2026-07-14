import type { Dog, Alert, PatrolTask } from '@/types'

export const demoDogs: Dog[] = [
  { id: 'go2-001', name: '猎犬-01', status: 'patrolling', battery: 78, position: { x: 3.2, y: 1.5, z: 0 }, orientation: { yaw: 45 }, speed: 0.3, temperature: 42, ip: '192.168.1.101', lastSeen: new Date().toISOString(), currentTask: '区域A巡逻' },
  { id: 'go2-002', name: '猎犬-02', status: 'online', battery: 92, position: { x: -1.0, y: 2.0, z: 0 }, orientation: { yaw: 180 }, speed: 0, temperature: 38, ip: '192.168.1.102', lastSeen: new Date().toISOString() },
  { id: 'go2-003', name: '猎犬-03', status: 'charging', battery: 34, position: { x: 0, y: 0, z: 0 }, orientation: { yaw: 0 }, speed: 0, temperature: 35, ip: '192.168.1.103', lastSeen: new Date().toISOString() },
  { id: 'go2-004', name: '猎犬-04', status: 'offline', battery: 12, position: { x: 5.1, y: -2.3, z: 0 }, orientation: { yaw: 90 }, speed: 0, temperature: 28, ip: '192.168.1.104', lastSeen: new Date(Date.now() - 3600000).toISOString() },
]

export const demoAlerts: Alert[] = [
  { id: 'a1', type: 'intrusion', level: 'critical', dogId: 'go2-001', dogName: '猎犬-01', message: '检测到未授权人员进入禁区', position: { x: 3.5, y: 1.8 }, timestamp: new Date().toISOString(), acknowledged: false, resolved: false },
  { id: 'a2', type: 'obstacle', level: 'warning', dogId: 'go2-001', dogName: '猎犬-01', message: '导航路径受阻，正在重新规划', timestamp: new Date(Date.now() - 120000).toISOString(), acknowledged: false, resolved: false },
  { id: 'a3', type: 'low_battery', level: 'warning', dogId: 'go2-004', dogName: '猎犬-04', message: '电量低于15%，建议立即充电', timestamp: new Date(Date.now() - 300000).toISOString(), acknowledged: true, resolved: false },
  { id: 'a4', type: 'offline', level: 'critical', dogId: 'go2-004', dogName: '猎犬-04', message: '通信链路中断，超过60秒无响应', timestamp: new Date(Date.now() - 600000).toISOString(), acknowledged: true, resolved: false },
  { id: 'a5', type: 'system', level: 'info', message: '系统自检完成，所有传感器正常', timestamp: new Date(Date.now() - 900000).toISOString(), acknowledged: true, resolved: true },
]

export const demoTasks: PatrolTask[] = [
  { id: 't1', name: '区域A日间巡逻', dogId: 'go2-001', dogName: '猎犬-01', status: 'active', progress: 45, waypoints: [], createdAt: new Date(Date.now() - 1800000).toISOString(), startedAt: new Date(Date.now() - 1200000).toISOString() },
  { id: 't2', name: '周界巡逻-B', dogId: 'go2-002', dogName: '猎犬-02', status: 'pending', progress: 0, waypoints: [], createdAt: new Date(Date.now() - 600000).toISOString() },
  { id: 't3', name: '夜间巡逻-Alpha', dogId: '', dogName: '--', status: 'completed', progress: 100, waypoints: [], createdAt: new Date(Date.now() - 7200000).toISOString(), startedAt: new Date(Date.now() - 7000000).toISOString(), completedAt: new Date(Date.now() - 3600000).toISOString() },
]

export function statusLabel(s: Dog['status']) {
  const map: Record<string, string> = { online: '在线', offline: '离线', patrolling: '巡逻中', charging: '充电中', error: '异常' }
  return map[s] || s
}
export function statusColor(s: Dog['status']) {
  const map: Record<string, string> = { online: 'text-accent-green', offline: 'text-accent-red', patrolling: 'text-accent-cyan', charging: 'text-accent-yellow', error: 'text-accent-orange' }
  return map[s] || 'text-text-secondary'
}
export function alertLevelColor(l: Alert['level']) {
  return l === 'critical' ? 'text-accent-red' : l === 'warning' ? 'text-accent-yellow' : 'text-accent-blue'
}
export function alertLevelBg(l: Alert['level']) {
  return l === 'critical' ? 'bg-accent-red/10 border-accent-red/30' : l === 'warning' ? 'bg-accent-yellow/10 border-accent-yellow/30' : 'bg-accent-blue/10 border-accent-blue/30'
}
export function taskStatusLabel(s: PatrolTask['status']) {
  const map: Record<string, string> = { pending: '待执行', active: '执行中', completed: '已完成', failed: '失败', paused: '已暂停' }
  return map[s] || s
}
export function taskStatusColor(s: PatrolTask['status']) {
  const map: Record<string, string> = { pending: 'text-accent-yellow', active: 'text-accent-cyan', completed: 'text-accent-green', failed: 'text-accent-red', paused: 'text-text-secondary' }
  return map[s] || 'text-text-secondary'
}
export function formatTime(iso: string) {
  return new Date(iso).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })
}
