<script setup lang="ts">
import { computed } from 'vue'
import { useWsStore } from '@/stores/websocket'
import { useDogsStore } from '@/stores/dogs'
import MultimodalScoreWidget from './MultimodalScoreWidget.vue'

const ws = useWsStore()
const dogs = useDogsStore()

const activeDog = computed(() => dogs.dogs[0])
const dogId = computed(() => activeDog.value?.id || 'go2-001')
const score = computed(() => ws.multimodalScores[dogId.value] || null)

const task = computed(() => ws.tasks.find(t => t.status === 'active') || ws.tasks[0])
const progressPct = computed(() => Math.round((task.value?.progress ?? 0) * 100))
const totalWp = computed(() => task.value?.waypoints?.length ?? 0)
const currentWp = computed(() => Math.min(totalWp.value, Math.ceil(progressPct.value / 100 * totalWp.value) || 1))

const telems = computed(() => [
  { label: '电量', val: (activeDog.value?.battery ?? 0) + '%', tone: (activeDog.value?.battery ?? 0) <= 20 ? 'danger' : '' },
  { label: 'CPU 温度', val: (activeDog.value?.temperature ?? 42) + '°C' },
  { label: '行进速度', val: (activeDog.value?.speed ?? 0).toFixed(2) + ' m/s' },
  { label: '信号强度', val: '+86%' },
  { label: 'GPS', val: '已连接', tone: 'safe' },
  { label: '延迟', val: '42 ms' },
])

const recentAlerts = computed(() => ws.alerts.slice(0, 6))
function lvlTag(l: string) {
  if (l === 'critical') return { cls: 'critical', text: '高' }
  if (l === 'warning') return { cls: 'medium', text: '中' }
  return { cls: 'low', text: '低' }
}
function hhmmss(ts: string) {
  try { return new Date(ts).toLocaleTimeString('zh-CN', { hour12: false }) }
  catch { return '--:--:--' }
}
</script>

<template>
  <div class="sb">
    <!-- 1. 多模态评分 -->
    <MultimodalScoreWidget :score="score" />

    <!-- 2. 巡逻任务 -->
    <section class="panel sb-mod rise" style="animation-delay:.16s">
      <div class="panel-header"><div class="panel-title"><span class="pip"></span>巡逻任务</div>
        <span class="tag" :class="task?.status==='active' ? 'low' : 'neutral'">{{ task?.status === 'active' ? '巡逻中' : '待命' }}</span></div>
      <div class="sb-body mi-body">
        <div class="mi-prog">
          <div class="bar success"><i :style="{ width: progressPct + '%' }"></i></div>
          <span class="tnum mi-prog-num">{{ progressPct }}%</span>
        </div>
        <div class="mi-grid">
          <div><span class="micro">当前点位</span><span class="tnum">P{{ String(currentWp).padStart(2, '0') }}</span></div>
          <div><span class="micro">下一点位</span><span class="tnum">P{{ String(Math.min(totalWp, currentWp + 1)).padStart(2, '0') }}</span></div>
          <div><span class="micro">点位数</span><span class="tnum">{{ totalWp }}</span></div>
          <div><span class="micro">预计完成</span><span class="tnum">08:42</span></div>
        </div>
      </div>
    </section>

    <!-- 3. 设备遥测 -->
    <section class="panel sb-mod rise" style="animation-delay:.20s">
      <div class="panel-header"><div class="panel-title"><span class="pip"></span>设备遥测</div>
        <span class="status-dot" :class="ws.connected ? 'online' : 'offline'"></span></div>
      <div class="sb-body te-grid">
        <div v-for="t in telems" :key="t.label" class="te-cell" :class="t.tone">
          <span class="micro">{{ t.label }}</span>
          <span class="tnum te-val">{{ t.val }}</span>
        </div>
      </div>
    </section>

    <!-- 4. 入侵告警 -->
    <section class="panel sb-mod rise" style="animation-delay:.24s">
      <div class="panel-header"><div class="panel-title"><span class="pip"></span>入侵告警</div>
        <span class="tag neutral tnum">{{ ws.alerts.length }}</span></div>
      <div class="sb-body al-body">
        <div v-if="!recentAlerts.length" class="al-empty">暂无告警 · 区域安全</div>
        <div v-for="a in recentAlerts" :key="a.id" class="al-row">
          <span class="tnum al-time">{{ hhmmss(a.timestamp) }}</span>
          <span class="tag" :class="lvlTag(a.level).cls">{{ lvlTag(a.level).text }}</span>
          <span class="al-msg">{{ a.message }}</span>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.sb { display: grid; grid-template-columns: 1.25fr 1fr 1fr 1.4fr; gap: 12px; height: 100%; }
.sb-mod { height: 100%; overflow: hidden; display: flex; flex-direction: column; }
.sb-body { padding: 12px 16px; flex: 1; min-height: 0; }

/* mission */
.mi-body { display: flex; flex-direction: column; gap: 12px; justify-content: center; }
.mi-prog { display: flex; align-items: center; gap: 10px; }
.mi-prog .bar { flex: 1; height: 8px; }
.mi-prog-num { font-size: 14px; font-weight: 700; color: var(--color-success); }
.mi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.mi-grid > div { display: flex; flex-direction: column; gap: 2px; }
.mi-grid .tnum { font-size: 14px; font-weight: 700; color: var(--color-text); }

/* telemetry */
.te-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; align-content: center; }
.te-cell { display: flex; flex-direction: column; gap: 2px; padding: 7px 10px; background: var(--color-surface-2); border-radius: 7px; border: 1px solid var(--color-line); }
.te-val { font-size: 14px; font-weight: 700; color: var(--color-text); }
.te-cell.danger .te-val { color: var(--color-danger); }
.te-cell.safe .te-val { color: var(--color-success); }

/* alerts */
.al-body { display: flex; flex-direction: column; gap: 4px; overflow-y: auto; }
.al-row { display: grid; grid-template-columns: 64px 36px 1fr; align-items: center; gap: 8px; padding: 5px 0; border-bottom: 1px dashed var(--color-line); }
.al-row:last-child { border-bottom: none; }
.al-time { font-size: 11px; color: var(--color-muted); }
.al-msg { font-size: 12px; color: var(--color-text-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.al-empty { color: var(--color-muted); font-size: 12px; text-align: center; padding: 20px 0; }
</style>
