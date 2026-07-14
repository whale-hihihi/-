<script setup lang="ts">
import { computed, ref } from 'vue'
import { useWsStore } from '@/stores/websocket'
import { useDogsStore } from '@/stores/dogs'
import { deployPatrol, cancelPatrol, fetchPatrols } from '@/composables/useBackendApi'

const ws = useWsStore()
const dogs = useDogsStore()

const activeDog = computed(() => dogs.dogs[0])
const dogId = computed(() => activeDog.value?.id || 'go2-001')

const task = computed(() => ws.tasks.find(t => t.status === 'active') || ws.tasks[0])
const busy = ref(false)
const flash = ref('')

// ── 运动控制：按住语义（mousedown 发 move_*，松开发 stop）──
function hold(cmd: string) {
  ws.send({ type: 'command', dog_id: dogId.value, command: cmd })
}
function release() {
  ws.send({ type: 'command', dog_id: dogId.value, command: 'stop' })
}
function tap(cmd: string) {
  ws.send({ type: 'command', dog_id: dogId.value, command: cmd })
  flash.value = cmd; setTimeout(() => (flash.value = ''), 600)
}

// ── 巡逻操作 ──
async function startPatrol() {
  if (!task.value) return
  busy.value = true
  try { await deployPatrol(task.value.id) } finally { busy.value = false }
}
async function pausePatrol() {
  if (!task.value) return
  busy.value = true
  try { await cancelPatrol(task.value.id) } finally { busy.value = false }
}
async function replan() {
  busy.value = true
  try { await fetchPatrols() } finally { busy.value = false }
}

const gait = computed(() => {
  const g = activeDog.value?.gaitType
  return g === 2 ? 'Trot 小跑' : g === 3 ? 'Climb 攀爬' : 'Walk 常步'
})
</script>

<template>
  <aside class="cp">
    <!-- 1. 机器狗状态 -->
    <section class="panel cp-sec rise" style="animation-delay:.02s">
      <div class="panel-header"><div class="panel-title"><span class="pip"></span>机器狗状态</div>
        <span class="tag neutral tnum">DOG-A01</span></div>
      <div class="panel-body cp-kv">
        <div class="kv"><span class="micro">编号</span><span class="tnum">{{ activeDog?.name || 'K9-01' }}</span></div>
        <div class="kv"><span class="micro">模式</span><span>自主巡逻</span></div>
        <div class="kv"><span class="micro">步态</span><span>{{ gait }}</span></div>
        <div class="kv"><span class="micro">速度</span><span class="tnum">{{ (activeDog?.speed ?? 0).toFixed(2) }} m/s</span></div>
        <div class="kv"><span class="micro">电量</span>
          <span class="kv-bar"><i :style="{ width: (activeDog?.battery ?? 0) + '%' }"></i></span>
          <span class="tnum">{{ activeDog?.battery ?? 0 }}%</span></div>
        <div class="kv"><span class="micro">网络</span>
          <span class="flex items-center gap-1"><span class="status-dot" :class="ws.connected ? 'online' : 'offline'"></span>{{ ws.connected ? '在线' : '离线' }}</span></div>
      </div>
    </section>

    <!-- 2. 运动控制 -->
    <section class="panel cp-sec rise" style="animation-delay:.06s">
      <div class="panel-header"><div class="panel-title"><span class="pip"></span>运动控制</div>
        <span class="micro">{{ flash || 'HOLD' }}</span></div>
      <div class="panel-body">
        <div class="dpad">
          <span></span>
          <button class="dpad-btn" @mousedown="hold('move_forward')" @mouseup="release" @mouseleave="release"
            @touchstart.prevent="hold('move_forward')" @touchend.prevent="release">前进</button>
          <span></span>
          <button class="dpad-btn" @mousedown="hold('move_left')" @mouseup="release" @mouseleave="release"
            @touchstart.prevent="hold('move_left')" @touchend.prevent="release">左移</button>
          <button class="dpad-btn stop" @click="tap('stop')">停止</button>
          <button class="dpad-btn" @mousedown="hold('move_right')" @mouseup="release" @mouseleave="release"
            @touchstart.prevent="hold('move_right')" @touchend.prevent="release">右移</button>
          <span></span>
          <button class="dpad-btn" disabled title="固件暂不支持后退">后退</button>
          <span></span>
        </div>
        <div class="cp-row">
          <button class="dpad-btn" @mousedown="hold('rotate_left')" @mouseup="release" @mouseleave="release"
            @touchstart.prevent="hold('rotate_left')" @touchend.prevent="release">↺ 左转</button>
          <button class="dpad-btn" @mousedown="hold('rotate_right')" @mouseup="release" @mouseleave="release"
            @touchstart.prevent="hold('rotate_right')" @touchend.prevent="release">右转 ↻</button>
        </div>
        <div class="cp-row cp-stance">
          <button class="btn" @click="tap('recovery_stand')">站起</button>
          <button class="btn" @click="tap('balance_stand')">平衡站</button>
          <button class="btn" @click="tap('damp')">放松</button>
        </div>
      </div>
    </section>

    <!-- 3. 连接设置 -->
    <section class="panel cp-sec rise" style="animation-delay:.10s">
      <div class="panel-header"><div class="panel-title"><span class="pip"></span>连接设置</div></div>
      <div class="panel-body cp-links">
        <div class="ln"><span>RTSP 视频流</span><span class="status-dot online"></span></div>
        <div class="ln"><span>RGB 摄像头</span><span class="status-dot online"></span></div>
        <div class="ln"><span>热成像</span><span class="status-dot online"></span></div>
        <div class="ln"><span>云台</span><span class="status-dot online"></span></div>
        <button class="btn primary cp-connect" @click="ws.connected ? ws.disconnect() : ws.connect()">
          {{ ws.connected ? '断开连接' : '建立连接' }}
        </button>
      </div>
    </section>

    <!-- 4. 巡逻操作 -->
    <section class="panel cp-sec rise" style="animation-delay:.14s">
      <div class="panel-header"><div class="panel-title"><span class="pip"></span>巡逻操作</div>
        <span v-if="task" class="tag low tnum">TASK {{ task.id.slice(-4) }}</span></div>
      <div class="panel-body cp-patrol">
        <button class="btn primary" :disabled="!task || busy" @click="startPatrol">开始巡逻</button>
        <button class="btn danger" :disabled="!task || busy" @click="pausePatrol">暂停任务</button>
        <button class="btn" @click="tap('stop')">返航</button>
        <button class="btn ghost" :disabled="busy" @click="replan">重新规划</button>
      </div>
    </section>
  </aside>
</template>

<style scoped>
.cp { display: flex; flex-direction: column; gap: 12px; height: 100%; overflow-y: auto; padding-right: 2px; }
.cp-sec { flex: none; }
.cp-kv { display: flex; flex-direction: column; gap: 9px; }
.kv { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--color-text-2); }
.kv > span:first-child { width: 42px; }
.kv > span:last-child { margin-left: auto; font-weight: 600; color: var(--color-text); }
.kv-bar { flex: 1; height: 6px; border-radius: 4px; background: var(--color-inset); overflow: hidden; }
.kv-bar > i { display: block; height: 100%; background: linear-gradient(90deg, var(--color-cyan), var(--color-primary)); }

.dpad { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; }
.dpad > span { visibility: hidden; }
.dpad-btn { width: 100%; }
.cp-row { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin-top: 7px; }
.cp-stance { grid-template-columns: repeat(3, 1fr); }
.cp-stance .btn { padding: 7px 6px; font-size: 12px; }

.cp-links { display: flex; flex-direction: column; gap: 8px; }
.ln { display: flex; align-items: center; justify-content: space-between; font-size: 12.5px; color: var(--color-text-2); }
.cp-connect { margin-top: 4px; }

.cp-patrol { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.cp-patrol .btn { padding: 9px 8px; }
</style>
