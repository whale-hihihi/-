<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useWsStore } from '@/stores/websocket'
import { useDogsStore } from '@/stores/dogs'
import { createPatrol } from '@/composables/useBackendApi'
import { loadAmap, hasAmapKey } from '@/utils/amap'
import { wgs84ToGcj02, gcj02ToWgs84, haversineMeters } from '@/utils/coord'
import type { Waypoint } from '@/types'

const ws = useWsStore()
const dogs = useDogsStore()

const useAmap = hasAmapKey()
const amapEl = ref<HTMLDivElement | null>(null)
const mapReady = ref(false)
const loadFailed = ref(false)

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let map: any = null
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let routeLayer: any = null // OverlayGroup：草稿航点 + 路线 + 参考线 + 告警
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let dogMarker: any = null

const addMode = ref(false)
const draft = ref<Waypoint[]>([]) // 草稿航点，统一存 WGS-84（后端 / 狗 GPS 都认这个）
const history = ref<Waypoint[][]>([]) // 撤销栈（增删/移位/排序前各快照一次）
const dragIdx = ref<number | null>(null) // 列表拖拽排序：起始下标
const overIdx = ref<number | null>(null) // 列表拖拽排序：悬停下标
const busy = ref(false)
const savedMsg = ref('')
const savedKind = ref<'ok' | 'err'>('ok')
let msgTimer: ReturnType<typeof setTimeout> | undefined
function flash(text: string, kind: 'ok' | 'err' = 'ok') {
  savedMsg.value = text
  savedKind.value = kind
  clearTimeout(msgTimer)
  msgTimer = setTimeout(() => (savedMsg.value = ''), 4500)
}

const activeDog = computed(() => dogs.dogs[0])
const task = computed(() => ws.tasks.find(t => t.status === 'active') || ws.tasks[0])

// ── 读数面板（基于 WGS-84）──
const dogCoord = computed(() => {
  const p = activeDog.value?.position
  return {
    lat: Number.isFinite(p?.y) ? p!.y.toFixed(6) : '—',
    lng: Number.isFinite(p?.x) ? p!.x.toFixed(6) : '—',
  }
})
const routeLenM = computed(() => {
  const pts = draft.value.map(w => [w.x, w.y] as [number, number])
  let len = 0
  for (let i = 1; i < pts.length; i++) len += haversineMeters(pts[i - 1], pts[i])
  return Math.round(len)
})
const etaMin = computed(() => (routeLenM.value > 0 ? Math.max(1, Math.round(routeLenM.value / 65)) : 0))

function dogWgs(): [number, number] | null {
  const p = activeDog.value?.position
  if (p && Number.isFinite(p.x) && Number.isFinite(p.y) && (p.x !== 0 || p.y !== 0)) return [p.x, p.y]
  return null
}

// ── 图标（HTML 内联，贴合浅色工作台）──
function wpIcon(n: number) {
  return `<div style="width:30px;height:30px;border-radius:50%;background:#fff;border:2.5px solid #00a6c8;display:flex;align-items:center;justify-content:center;font:700 12px 'Source Code Pro',monospace;color:#1d8cf8;box-shadow:0 2px 7px rgba(20,50,80,.22)">${n}</div>`
}
function dogIcon() {
  return `<div style="position:relative;width:20px;height:20px"><div style="position:absolute;inset:-8px;border-radius:50%;background:rgba(31,175,99,.22)"></div><div style="position:absolute;left:3px;top:3px;width:14px;height:14px;border-radius:50%;background:#1faf63;border:2.5px solid #fff;box-shadow:0 2px 6px rgba(0,0,0,.25)"></div></div>`
}
function alertIcon(level: string) {
  const c = level === 'critical' ? '#e5484d' : '#f59e0b'
  return `<div style="width:12px;height:12px;border-radius:50%;background:${c};box-shadow:0 0 0 5px ${c}33,0 1px 3px rgba(0,0,0,.2)"></div>`
}

// ── 初始化 ──
onMounted(async () => {
  if (!useAmap) return
  try {
    const AMap = await loadAmap()
    initMap(AMap)
  } catch (e) {
    console.warn('[MapPanel] 高德地图加载失败，回退示意图', e)
    loadFailed.value = true
  }
})

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function initMap(AMap: any) {
  const dw = dogWgs()
  // 地图必须先有个中心；随后 locateCurrent() 用浏览器 GPS 直接居中到「我」的当前位置
  const centerGcj = dw ? wgs84ToGcj02(dw[0], dw[1]) : [105.0, 35.0]
  map = new AMap.Map(amapEl.value, {
    zoom: dw ? 17 : 4,
    center: centerGcj,
    mapStyle: 'amap://styles/whitesmoke',
    viewMode: '2D',
  })
  routeLayer = new AMap.OverlayGroup([])
  map.add(routeLayer)
  map.on('click', onMapClick)

  dogMarker = new AMap.Marker({ position: centerGcj, content: dogIcon(), offset: new AMap.Pixel(-10, -10) })
  map.add(dogMarker)

  mapReady.value = true
  redraw()
  locateCurrent()
}

// 直接定位到「我」的当前位置。国内优先用高德 Geolocation（走高德位置服务，
// 不依赖 Google，IP 库也是国内的，比浏览器原生 navigator.geolocation 准得多）。
function locateCurrent() {
  if (!map) return
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const AMap: any = (window as any).AMap
  flash('正在定位当前位置…', 'ok')
  AMap.plugin('AMap.Geolocation', () => {
    const geo = new AMap.Geolocation({
      enableHighAccuracy: true, // 高精度：GPS / Wi-Fi
      timeout: 10000,
      maximumAge: 0,
      convert: true, // 自动转成高德坐标 GCJ-02（故下面无需手动 wgs84ToGcj02）
      GeoLocationFirst: true, // 浏览器 GPS 优先，失败再用 IP 兜底
      noIpLocate: 0, // 允许 IP 定位兜底（国内常用）
      showButton: false, showMarker: false, showCircle: false,
      panToLocation: false, zoomToAccuracy: false,
    })
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    geo.getCurrentPosition((status: string, result: any) => {
      if (status === 'complete' && result?.position) {
        const pos = result.position
        const lng = typeof pos.getLng === 'function' ? pos.getLng() : pos[0]
        const lat = typeof pos.getLat === 'function' ? pos.getLat() : pos[1]
        map.setZoomAndCenter(17, [lng, lat])
        const acc = Math.round(result.accuracy || 0)
        // accuracy 很大 → 多半是 IP 级定位（城市级，非 GPS/Wi-Fi）
        const viaIp = acc >= 1000
        flash(
          `已定位 ${lat.toFixed(5)}, ${lng.toFixed(5)}${viaIp ? `（IP级 · 约${acc}m）` : `（精度±${acc}m）`}`,
          'ok',
        )
      } else {
        navigatorGeoFallback() // 高德也失败 → 退化浏览器原生定位
      }
    })
  })
}

// 兜底：浏览器原生 navigator.geolocation（输出 WGS-84，需手动转 GCJ-02）
function navigatorGeoFallback() {
  if (!('geolocation' in navigator)) { flash('定位失败：当前环境不支持地理定位', 'err'); return }
  navigator.geolocation.getCurrentPosition(
    pos => {
      const [lng, lat] = wgs84ToGcj02(pos.coords.longitude, pos.coords.latitude)
      map.setZoomAndCenter(17, [lng, lat])
      flash(`已定位（浏览器GPS）${pos.coords.latitude.toFixed(5)}, ${pos.coords.longitude.toFixed(5)}`, 'ok')
    },
    () => flash('定位失败，已显示默认视图（可手动拖动地图）', 'err'),
    { enableHighAccuracy: true, timeout: 8000, maximumAge: 10000 },
  )
}

// ── 点击加点：高德给的是 GCJ-02 → 转成 WGS-84 再存（"转换输出为可用数据"）──
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function onMapClick(e: any) {
  if (!addMode.value || !map) return
  const lngGcj = e.lnglat.getLng()
  const latGcj = e.lnglat.getLat()
  const [lngWgs, latWgs] = gcj02ToWgs84(lngGcj, latGcj)
  pushHistory()
  draft.value.push({
    id: 'wp-' + Date.now(),
    index: draft.value.length,
    x: +lngWgs.toFixed(7),
    y: +latWgs.toFixed(7),
    yaw: 0,
    label: `P${draft.value.length + 1}`,
  })
  redraw()
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function redraw() {
  if (!map || !routeLayer) return
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const AMap: any = (window as any).AMap
  routeLayer.clearOverlays()

  // 参考线：当前任务既有航点（只读，灰色虚线）
  const refWps = task.value?.waypoints || []
  if (refWps.length >= 2) {
    const path = refWps.map(w => wgs84ToGcj02(w.x, w.y))
    routeLayer.addOverlay(
      new AMap.Polyline({
        path,
        strokeColor: '#9aa7b3',
        strokeWeight: 3,
        strokeOpacity: 0.6,
        strokeStyle: 'dashed',
        lineJoin: 'round',
      }),
    )
  }

  // 草稿航点 + 路线（蓝色实线）
  const gcj = draft.value.map(w => wgs84ToGcj02(w.x, w.y))
  if (gcj.length >= 2) {
    routeLayer.addOverlay(
      new AMap.Polyline({
        path: gcj,
        strokeColor: '#1d8cf8',
        strokeWeight: 4,
        strokeOpacity: 0.9,
        lineJoin: 'round',
        lineCap: 'round',
      }),
    )
  }
  gcj.forEach((p, i) => {
    const m = new AMap.Marker({
      position: p, content: wpIcon(i + 1), offset: new AMap.Pixel(-15, -15),
      draggable: true, cursor: 'move',
    })
    m.on('rightclick', (ev: any) => {
      try { ev?.originEvent?.preventDefault?.() } catch { /* 吞掉浏览器右键菜单 */ }
      deleteWaypoint(i)
    })
    m.on('dragend', () => {
      const pos = m.getPosition() // 拖落点（GCJ-02）
      const [lngW, latW] = gcj02ToWgs84(pos.getLng(), pos.getLat())
      moveWaypoint(i, +lngW.toFixed(7), +latW.toFixed(7))
    })
    routeLayer.addOverlay(m)
  })

  // 告警点（WGS-84 → GCJ-02）
  ws.alerts
    .filter(a => a.position)
    .slice(0, 12)
    .forEach(a => {
      const [gl, ga] = wgs84ToGcj02(a.position!.x, a.position!.y)
      routeLayer.addOverlay(new AMap.Marker({ position: [gl, ga], content: alertIcon(a.level), offset: new AMap.Pixel(-6, -6) }))
    })
}

// 狗位置（telemetry，WGS-84）→ GCJ-02 上屏
watch(
  () => activeDog.value?.position,
  () => {
    if (!mapReady.value || !dogMarker) return
    const w = dogWgs()
    if (w) dogMarker.setPosition(wgs84ToGcj02(w[0], w[1]))
  },
  { deep: true },
)
watch(() => task.value?.id, () => {
  if (mapReady.value) redraw()
})

// ── 按钮 ──
function toggleAdd() {
  addMode.value = !addMode.value
  if (map) map.setDefaultCursor(addMode.value ? 'crosshair' : '')
}
function clearRoute() {
  if (!draft.value.length) return
  pushHistory()
  draft.value = []
  redraw()
}
async function saveTask() {
  if (!draft.value.length) { flash('请先在地图上添加点位', 'err'); return }
  busy.value = true
  try {
    await createPatrol({
      task_name: `巡逻任务 ${new Date().toLocaleString('zh-CN', { hour12: false })}`,
      assigned_dog_id: activeDog.value?.id,
      waypoints: draft.value.map((w, i) => ({
        sequence_order: i + 1,
        longitude: w.x,
        latitude: w.y,
        // action_type 是 MySQL ENUM('PASS','SCAN','HOVER','OBSERVE')，只能传合法值
        action_type: 'PASS',
      })),
    })
    flash(`✓ 已保存 ${draft.value.length} 个航点（WGS-84）到后端`, 'ok')
  } catch {
    flash('保存失败：后端 /api/v1/patrols 不可达', 'err')
  } finally {
    busy.value = false
  }
}

// ── 编辑：右键删点 / 拖标记移位 / 撤销 / 列表拖拽排序 ──
function pushHistory() {
  history.value.push(JSON.parse(JSON.stringify(draft.value)))
  if (history.value.length > 50) history.value.shift()
}
function undo() {
  const prev = history.value.pop()
  if (!prev) return
  draft.value = prev
  redraw()
}
function deleteWaypoint(i: number) {
  pushHistory()
  draft.value.splice(i, 1)
  draft.value.forEach((w, idx) => (w.index = idx))
  redraw()
}
function moveWaypoint(i: number, lngWgs: number, latWgs: number) {
  if (!draft.value[i]) return
  pushHistory()
  draft.value[i].x = lngWgs
  draft.value[i].y = latWgs
  redraw() // 重建标记，落在 WGS84→GCJ02 的位置（≈拖落点，无跳动）
}
function onWpDragStart(i: number) { dragIdx.value = i }
function onWpDragOver(i: number) { overIdx.value = i }
function onWpDrop(i: number) {
  const from = dragIdx.value
  dragIdx.value = null
  overIdx.value = null
  if (from == null || from === i) return
  pushHistory()
  const arr = [...draft.value]
  const [moved] = arr.splice(from, 1)
  arr.splice(i, 0, moved)
  arr.forEach((w, idx) => (w.index = idx))
  draft.value = arr
  redraw()
}
function focusWp(i: number) {
  if (!map || !draft.value[i]) return
  map.panTo(wgs84ToGcj02(draft.value[i].x, draft.value[i].y))
}
function onKey(e: KeyboardEvent) {
  if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== 'z') return
  const tag = (e.target as HTMLElement)?.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA') return
  e.preventDefault()
  undo()
}
onMounted(() => window.addEventListener('keydown', onKey))

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKey)
  clearTimeout(msgTimer)
  try {
    map?.destroy()
  } catch {
    /* noop */
  }
})
</script>

<template>
  <section class="panel mp rise" style="animation-delay:.08s">
    <div class="panel-header">
      <div class="panel-title"><span class="pip"></span>巡逻路线规划地图</div>
      <div class="mp-tools">
        <button class="mp-tool" :class="{ active: addMode }" :disabled="!mapReady" @click="toggleAdd">
          {{ addMode ? '◉ 点击地图加点' : '添加点位' }}
        </button>
        <button class="mp-tool" :disabled="!draft.length" @click="clearRoute">清空路线</button>
        <button class="mp-tool mp-save" :disabled="busy || !draft.length" @click="saveTask">保存任务</button>
        <span v-if="draft.length" class="tag neutral tnum">{{ draft.length }} 点</span>
      </div>
    </div>

    <div class="mp-map">
      <div v-if="useAmap" ref="amapEl" class="mp-amap"></div>

      <!-- 无 Key / 加载失败：示意图占位 -->
      <div v-else class="mp-fallback">
        <svg width="100%" height="100%" viewBox="0 0 1000 640" preserveAspectRatio="xMidYMid slice">
          <defs>
            <pattern id="mpgrid" width="40" height="40" patternUnits="userSpaceOnUse">
              <path d="M40 0H0V40" fill="none" stroke="rgba(20,50,80,.06)" stroke-width="1" />
            </pattern>
          </defs>
          <rect x="0" y="0" width="1000" height="640" fill="url(#mpgrid)" />
        </svg>
        <div class="mp-fallback-msg">
          <strong>未启用高德地图</strong>
          <span class="micro">在 <code>.env</code> 配置 <code>VITE_AMAP_KEY</code>（Web端 JS API）后显示真实地图</span>
        </div>
      </div>

      <!-- 加载中提示（仅 Amap 模式）-->
      <div v-if="useAmap && !mapReady" class="mp-status">
        <span v-if="!loadFailed" class="micro">正在加载高德地图…</span>
      </div>

      <!-- 左上：航点列表（拖拽排序 / 删除 / 点击聚焦 / 撤销）-->
      <div v-if="useAmap && mapReady && draft.length" class="mp-wplist">
        <div class="mp-wp-head">
          <span class="micro">航点列表 · {{ draft.length }}</span>
          <button class="mp-mini" :disabled="!history.length" @click="undo" title="撤销 (Ctrl+Z)">↶ 撤销</button>
        </div>
        <div class="mp-wp-body">
          <div
            v-for="(w, i) in draft"
            :key="w.id"
            class="mp-wp-row"
            :class="{ dragging: dragIdx === i, over: overIdx === i }"
            draggable="true"
            @dragstart="onWpDragStart(i)"
            @dragover.prevent="onWpDragOver(i)"
            @drop.prevent="onWpDrop(i)"
            @dragend="dragIdx = null; overIdx = null"
            @click="focusWp(i)"
          >
            <span class="mp-grip">⠿</span>
            <span class="mp-idx tnum">{{ i + 1 }}</span>
            <span class="mp-crd tnum">{{ w.y.toFixed(5) }}, {{ w.x.toFixed(5) }}</span>
            <button class="mp-del" title="删除该点" @click.stop="deleteWaypoint(i)">×</button>
          </div>
        </div>
        <div class="mp-wp-hint micro">右键标记删点 · 拖标记移位 · 拖本行排序</div>
      </div>

      <!-- 左下：坐标 / 路线 -->
      <div class="mp-readout">
        <div><span class="micro">狗坐标(WGS84)</span><span class="tnum">{{ dogCoord.lat }}, {{ dogCoord.lng }}</span></div>
        <div><span class="micro">路线长度</span><span class="tnum">{{ routeLenM }} m</span></div>
        <div><span class="micro">预计巡逻</span><span class="tnum">{{ etaMin }} min</span></div>
      </div>

      <!-- 右下：任务条 -->
      <div class="mp-task">
        <span class="micro">当前任务</span>
        <span class="mp-task-name">{{ task?.name || '园区夜间巡逻' }}</span>
        <span class="tag low tnum">点位 {{ task?.waypoints?.length || 0 }}</span>
        <span class="tag neutral">{{ task?.status === 'active' ? '巡逻中' : '已规划' }}</span>
        <span v-if="addMode" class="tag low">加点模式</span>
      </div>

      <div
        v-if="savedMsg"
        class="mp-msg"
        :class="{ err: savedKind === 'err' }"
      >{{ savedMsg }}</div>
    </div>
  </section>
</template>

<style scoped>
.mp { display: flex; flex-direction: column; height: 100%; overflow: hidden; }
.mp-tools { display: flex; gap: 6px; align-items: center; }
.mp-tool {
  font-size: 11px; padding: 4px 9px; border-radius: 6px; cursor: pointer;
  background: var(--color-surface-2); border: 1px solid var(--color-border); color: var(--color-text-2);
  font-family: var(--font-sans); transition: all .12s;
}
.mp-tool:hover:not(:disabled) { border-color: var(--color-primary); color: var(--color-primary); }
.mp-tool:disabled { opacity: .45; cursor: not-allowed; }
.mp-tool.active { background: var(--color-cyan); border-color: var(--color-cyan); color: #fff; }
.mp-save { background: var(--color-primary); border-color: var(--color-primary-dark); color: #fff; }
.mp-save:hover:not(:disabled) { filter: brightness(1.06); color: #fff; }

.mp-map { position: relative; flex: 1; min-height: 0; background: linear-gradient(180deg, #f7fbfd, #eef5fa); overflow: hidden; }
.mp-amap { position: absolute; inset: 0; }

.mp-fallback { position: absolute; inset: 0; }
.mp-fallback-msg {
  position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  display: flex; flex-direction: column; align-items: center; gap: 4px; text-align: center;
  background: rgba(255, 255, 255, .9); border: 1px solid var(--color-border);
  border-radius: 10px; padding: 14px 20px; color: var(--color-text-2);
}
.mp-fallback-msg strong { font-size: 13px; color: var(--color-text); }
.mp-fallback-msg code { font-family: var(--font-mono); background: var(--color-inset); padding: 1px 5px; border-radius: 4px; font-size: 11px; }

.mp-status { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; pointer-events: none; }

/* 航点列表浮层 */
.mp-wplist {
  position: absolute; left: 12px; top: 12px; z-index: 2; width: 214px;
  max-height: calc(100% - 24px); display: flex; flex-direction: column; overflow: hidden;
  background: rgba(255, 255, 255, .9); backdrop-filter: blur(6px);
  border: 1px solid var(--color-border); border-radius: 8px;
  box-shadow: 0 4px 14px rgba(20, 50, 80, .08);
}
.mp-wp-head { display: flex; align-items: center; justify-content: space-between; padding: 6px 10px; border-bottom: 1px solid var(--color-border); }
.mp-wp-head .micro { font-size: 9px; color: var(--color-text-2); }
.mp-mini { font-size: 10px; padding: 2px 8px; border-radius: 5px; cursor: pointer; background: var(--color-surface-2); border: 1px solid var(--color-border); color: var(--color-text-2); transition: all .12s; }
.mp-mini:hover:not(:disabled) { border-color: var(--color-primary); color: var(--color-primary); }
.mp-mini:disabled { opacity: .4; cursor: not-allowed; }
.mp-wp-body { overflow-y: auto; }
.mp-wp-row { display: flex; align-items: center; gap: 6px; padding: 5px 8px; cursor: grab; border-bottom: 1px solid rgba(0, 0, 0, .04); transition: background .1s; }
.mp-wp-row:hover { background: rgba(29, 140, 248, .06); }
.mp-wp-row.dragging { opacity: .45; }
.mp-wp-row.over { background: rgba(0, 166, 200, .14); box-shadow: inset 0 2px 0 var(--color-cyan); }
.mp-grip { color: var(--color-muted); font-size: 13px; line-height: 1; cursor: grab; }
.mp-idx { font-size: 10px; font-weight: 700; color: var(--color-primary); min-width: 14px; text-align: center; }
.mp-crd { font-size: 9.5px; color: var(--color-text-2); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mp-del { font-size: 13px; line-height: 1; width: 16px; height: 16px; border: none; background: transparent; color: var(--color-muted); cursor: pointer; border-radius: 4px; }
.mp-del:hover { background: rgba(229, 72, 77, .15); color: var(--color-danger); }
.mp-wp-hint { padding: 4px 10px; color: var(--color-muted); font-size: 8.5px; }

.mp-readout {
  position: absolute; left: 12px; bottom: 12px; z-index: 2;
  display: flex; flex-direction: column; gap: 3px;
  background: rgba(255, 255, 255, .82); backdrop-filter: blur(6px);
  border: 1px solid var(--color-border); border-radius: 8px; padding: 8px 12px;
}
.mp-readout div { display: flex; gap: 8px; align-items: baseline; }
.mp-readout .tnum { font-size: 12px; font-weight: 600; color: var(--color-text); }

.mp-task {
  position: absolute; right: 12px; bottom: 12px; z-index: 2;
  display: flex; align-items: center; gap: 8px;
  background: rgba(255, 255, 255, .82); backdrop-filter: blur(6px);
  border: 1px solid var(--color-border); border-radius: 8px; padding: 7px 12px;
}
.mp-task .micro { font-size: 9px; }
.mp-task-name { font-size: 12.5px; font-weight: 700; color: var(--color-text); }

.mp-msg {
  position: absolute; left: 50%; bottom: 56px; transform: translateX(-50%); z-index: 3;
  background: rgba(36, 179, 107, .95); color: #fff; font-size: 12px; font-weight: 600;
  padding: 6px 14px; border-radius: 8px; box-shadow: 0 4px 14px rgba(0, 0, 0, .18);
  animation: mpMsgIn .25s ease;
}
.mp-msg.err { background: rgba(229, 72, 77, .95); }
@keyframes mpMsgIn { from { opacity: 0; transform: translate(-50%, 6px); } to { opacity: 1; transform: translate(-50%, 0); } }
</style>
