import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { Alert, Detection, Dog, MultimodalScore, PatrolTask } from '@/types'
import { useDogsStore } from './dogs'

export const useWsStore = defineStore('websocket', () => {
  const alerts = ref<Alert[]>([])
  const tasks = ref<PatrolTask[]>([])
  const lidarPoints = ref<Record<string, Array<{x:number,y:number}>>>({})
  const detections = ref<Record<string, Detection[]>>({})
  const multimodalScores = ref<Record<string, MultimodalScore>>({})
  const connected = ref(false)
  let ws: WebSocket | null = null
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null
  let heartbeatTimer: ReturnType<typeof setInterval> | null = null

  function connect() {
    if (ws?.readyState === WebSocket.OPEN) return

    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
    ws = new WebSocket(`${proto}//${location.host}/ws`)

    ws.onopen = () => {
      connected.value = true
      // 注册为 browser 客户端
      ws!.send(JSON.stringify({
        type: 'register',
        client_type: 'browser',
        client_id: 'web-ui-' + Date.now(),
      }))
      heartbeatTimer = setInterval(() => ws?.send(JSON.stringify({ type: 'ping' })), 30000)
    }

    ws.onclose = () => {
      connected.value = false
      clearTimers()
      reconnectTimer = setTimeout(connect, 3000)
    }

    ws.onerror = () => ws?.close()

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data)
        dispatch(msg)
      } catch { /* ignore malformed */ }
    }
  }

  function dispatch(msg: Record<string, unknown>) {
    const dogsStore = useDogsStore()

    switch (msg.type) {
      case 'telemetry': {
        const data = msg.data as Record<string, unknown>
        const dogId = msg.dog_id as string
        if (dogId && data) {
          dogsStore.updateDog({
            id: dogId,
            name: `猎犬-${dogId.split('-')[1] || '01'}`,
            status: 'online',
            battery: (data.battery as number) ?? 0,
            position: (data.position as { x: number; y: number; z: number }) ?? { x: 0, y: 0, z: 0 },
            orientation: (data.orientation as { yaw: number }) ?? { yaw: 0 },
            speed: (data.speed as number) ?? 0,
            temperature: (data.temperature as number) ?? 0,
            gaitType: (data.gaitType as number) ?? undefined,
            ip: '',
            lastSeen: new Date().toISOString(),
          })
        }
        break
      }
      case 'alert': {
        const d = msg.data as Record<string, unknown>
        const levelMap: Record<string, Alert['level']> = {
          LOW: 'info', MEDIUM: 'warning', HIGH: 'warning', CRITICAL: 'critical',
        }
        const alertData: Alert = {
          id: (d.alert_id as string) || Date.now().toString(),
          type: 'system',
          level: levelMap[(d.alert_level as string)] || 'info',
          dogId: (d.dog_id as string) || undefined,
          message: (d.message as string) || '',
          timestamp: (d.created_at as string) || new Date().toISOString(),
          acknowledged: false,
          resolved: false,
        }
        alerts.value.unshift(alertData)
        if (alerts.value.length > 100) alerts.value = alerts.value.slice(0, 100)
        break
      }
      case 'task_update':
        tasks.value = msg.data as PatrolTask[]
        break
      case 'task_progress': {
        const tid = msg.task_id as string
        const progress = msg.progress as number
        const state = msg.state as string
        const currentWp = msg.current_waypoint as number
        const totalWp = msg.total_waypoints as number
        const idx = tasks.value.findIndex(t => t.id === tid)
        if (idx !== -1) {
          tasks.value[idx].progress = progress
          if (state === 'EXECUTING') tasks.value[idx].status = 'active'
          else if (state === 'COMPLETED') tasks.value[idx].status = 'completed'
          else if (state === 'FAILED') tasks.value[idx].status = 'failed'
          else if (state === 'CANCELLED') tasks.value[idx].status = 'failed'
        }
        break
      }
      case 'dog_status':
        if (msg.data) dogsStore.setDogs(msg.data as Dog[])
        break
      case 'lidar_scan': {
        const lid = msg.dog_id as string
        const pts = (msg.data as { points: Array<{x:number,y:number}> }).points
        if (lid && pts) {
          lidarPoints.value = { ...lidarPoints.value, [lid]: pts }
        }
        break
      }
      case 'detection': {
        const did = msg.dog_id as string
        const dets = (msg.data as { detections: Detection[] }).detections
        if (did && dets) {
          detections.value = { ...detections.value, [did]: dets }
        }
        break
      }
      case 'multimodal_score': {
        // 新通道：狗端多模态融合节点 → comm_server 广播。不改现有协议。
        const mid = msg.dog_id as string
        const payload = msg.data as MultimodalScore
        if (mid && payload) {
          multimodalScores.value = { ...multimodalScores.value, [mid]: payload }
        }
        break
      }
    }
  }

  function send(data: Record<string, unknown>) {
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(data))
    }
  }

  function disconnect() {
    clearTimers()
    ws?.close()
    ws = null
  }

  function clearTimers() {
    if (reconnectTimer) clearTimeout(reconnectTimer)
    if (heartbeatTimer) clearInterval(heartbeatTimer)
    reconnectTimer = null
    heartbeatTimer = null
  }

  return { alerts, tasks, lidarPoints, detections, multimodalScores, connected, connect, disconnect, send }
})
