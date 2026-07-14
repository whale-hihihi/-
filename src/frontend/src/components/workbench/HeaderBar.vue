<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { useAuthStore } from '@/stores/auth'
import { useWsStore } from '@/stores/websocket'
import { useDogsStore } from '@/stores/dogs'

const auth = useAuthStore()
const ws = useWsStore()
const dogs = useDogsStore()
const router = useRouter()

const activeDog = computed(() => dogs.dogs[0])
const battery = computed(() => activeDog.value?.battery ?? 0)
const now = ref(new Date())
let timer: ReturnType<typeof setInterval> | null = null

onMounted(() => { timer = setInterval(() => (now.value = new Date()), 1000) })
onUnmounted(() => { if (timer) clearInterval(timer) })

const hhmmss = computed(() => now.value.toLocaleTimeString('zh-CN', { hour12: false }))
const yyyymmdd = computed(() => {
  const d = now.value
  return `${d.getFullYear()}.${String(d.getMonth() + 1).padStart(2, '0')}.${String(d.getDate()).padStart(2, '0')}`
})

const batteryColor = computed(() => {
  const b = battery.value
  if (b <= 15) return 'var(--color-danger)'
  if (b <= 35) return 'var(--color-warning)'
  return 'var(--color-success)'
})

function logout() {
  auth.logout()
  ws.disconnect()
  router.push('/login')
}
</script>

<template>
  <header class="hb">
    <!-- 左：品牌 + 机器狗编号 -->
    <div class="hb-left">
      <div class="hb-mark">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6">
          <circle cx="7" cy="7" r="2.2" /><circle cx="17" cy="7" r="2.2" />
          <path d="M5 12l2 6M19 12l-2 6M9 9h6M9.5 16h5" stroke-linecap="round" />
        </svg>
      </div>
      <div class="hb-brand">
        <div class="hb-unit">Unitree Go2</div>
        <div class="hb-id tnum">巡逻单元 · {{ activeDog?.name?.replace('猎犬-', 'K9-') || 'K9-01' }}</div>
      </div>
    </div>

    <!-- 中：系统标题 -->
    <div class="hb-title">
      <span class="hb-title-main">基于机器狗的多模态身份验证与非法入侵检测系统</span>
    </div>

    <!-- 右：全局状态 + 时钟 + 登出 -->
    <div class="hb-right">
      <div class="hb-chip">
        <span class="status-dot" :class="ws.connected ? 'online' : 'offline'"></span>
        <span class="micro">{{ ws.connected ? '链路在线' : '链路断开' }}</span>
      </div>
      <div class="hb-chip"><span class="status-dot online"></span><span class="micro">GPS 已连接</span></div>
      <div class="hb-chip"><span class="status-dot online"></span><span class="micro">摄像头在线</span></div>
      <div class="hb-chip">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
          <rect x="2" y="7" width="16" height="10" rx="2" /><path d="M22 11v2" stroke-linecap="round" />
          <rect x="4" y="9" width="10" height="6" :fill="batteryColor" stroke="none" />
        </svg>
        <span class="tnum" :style="{ color: batteryColor }">{{ battery }}%</span>
      </div>

      <div class="hb-clock">
        <div class="hb-time tnum">{{ hhmmss }}</div>
        <div class="hb-date micro">{{ yyyymmdd }}</div>
      </div>

      <button class="btn ghost hb-logout" @click="logout" title="登出">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
          <path d="M15 12H4M9 8l-4 4 4 4M14 4h5v16h-5" stroke-linecap="round" stroke-linejoin="round" />
        </svg>
      </button>
    </div>
  </header>
</template>

<style scoped>
.hb {
  height: 64px; display: grid;
  grid-template-columns: 1fr auto 1fr; align-items: center;
  padding: 0 18px; gap: 16px;
  background: linear-gradient(180deg, #ffffff, #fbfdff);
  border: 1px solid var(--color-border);
  border-radius: 12px;
  box-shadow: 0 1px 2px rgba(16,32,52,.04), 0 6px 18px rgba(16,32,52,.04);
}
.hb-left { display: flex; align-items: center; gap: 12px; min-width: 0; }
.hb-mark {
  width: 38px; height: 38px; border-radius: 10px; flex: none;
  display: grid; place-items: center; color: var(--color-primary);
  background: linear-gradient(135deg, rgba(29,140,248,.12), rgba(0,166,200,.12));
  border: 1px solid rgba(29,140,248,.22);
}
.hb-unit { font-size: 13px; font-weight: 700; color: var(--color-text); letter-spacing: .02em; }
.hb-id { font-size: 11px; color: var(--color-muted); margin-top: 1px; }

.hb-title { text-align: center; min-width: 0; }
.hb-title-main {
  font-size: 17px; font-weight: 700; color: var(--color-text);
  letter-spacing: .04em;
  background: linear-gradient(90deg, #0f6fd6, #00a6c8);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; display: inline-block; max-width: 100%;
}

.hb-right { display: flex; align-items: center; gap: 8px; justify-content: flex-end; }
.hb-chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 10px; border-radius: 8px;
  background: var(--color-surface-2); border: 1px solid var(--color-border);
}
.hb-chip .tnum { font-size: 12px; font-weight: 700; }
.hb-clock { text-align: right; padding: 0 6px; border-left: 1px solid var(--color-line); margin-left: 2px; }
.hb-time { font-size: 17px; font-weight: 700; color: var(--color-text); line-height: 1.1; }
.hb-date { font-size: 9.5px; margin-top: 1px; }
.hb-logout { padding: 8px; border-radius: 8px; }
</style>
