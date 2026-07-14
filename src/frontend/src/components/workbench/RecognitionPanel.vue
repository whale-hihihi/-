<script setup lang="ts">
import { computed } from 'vue'
import { useWsStore } from '@/stores/websocket'
import { useDogsStore } from '@/stores/dogs'
import DetectionOverlay from '@/components/video/DetectionOverlay.vue'

const ws = useWsStore()
const dogs = useDogsStore()

const activeDog = computed(() => dogs.dogs[0])
const dogId = computed(() => activeDog.value?.id || 'go2-001')

// MJPEG 视频流：经 Vite/Nginx 代理 /camera → 视频桥 :8080
const streamUrl = computed(() => '/camera/stream')
const dets = computed(() => ws.detections[dogId.value] || [])
const score = computed(() => ws.multimodalScores[dogId.value] || null)

const topDet = computed(() => {
  if (!dets.value.length) return null
  return [...dets.value].sort((a, b) => (b.risk_score ?? 0) - (a.risk_score ?? 0))[0]
})

const identity = computed(() => {
  if (score.value?.best_match?.name) return { text: score.value.best_match.name, tag: 'safe', label: '白名单' }
  if (score.value?.decision === 'REJECTED') return { text: '陌生人', tag: 'high', label: '未授权' }
  return { text: '识别中', tag: 'neutral', label: '未知' }
})

const risk = computed(() => {
  const lvl = topDet.value?.threat_level || score.value?.decision
  if (lvl === 'CRITICAL' || lvl === 'REJECTED' || lvl === 'HIGH') return { text: '高', tag: 'critical' }
  if (lvl === 'MEDIUM') return { text: '中', tag: 'medium' }
  return { text: '低', tag: 'low' }
})

const fusionPct = computed(() => (score.value?.fusion != null ? Math.round(score.value.fusion * 100) : null))

function onImgError(e: Event) {
  const img = e.target as HTMLImageElement
  if (img) img.style.opacity = '0.25'
}
</script>

<template>
  <section class="panel rp rise" style="animation-delay:.04s">
    <div class="panel-header">
      <div class="panel-title"><span class="pip"></span>视觉 / 热成像识别<span class="rp-live">实时</span></div>
      <div class="rp-tags">
        <span class="tag safe">Verified</span>
        <span class="tag low">Whitelist</span>
      </div>
    </div>

    <div class="rp-stage">
      <!-- MJPEG -->
      <img v-if="streamUrl" :src="streamUrl" class="rp-video" alt="live" @error="onImgError" />
      <div v-else class="rp-nosig">无视频信号</div>

      <!-- 识别框叠加 -->
      <DetectionOverlay :detections="dets" />

      <!-- 录制角标 -->
      <div class="rp-rec"><span class="rp-rec-dot"></span>REC · {{ dogId }}</div>

      <!-- 右上识别计数 -->
      <div class="rp-count">{{ dets.length }} 目标</div>
    </div>

    <!-- 底部状态条 -->
    <div class="rp-foot">
      <div class="rp-cell"><span class="micro">目标 ID</span><span class="tnum">{{ score?.track_id || topDet?.class_label || 'T-001' }}</span></div>
      <div class="rp-cell"><span class="micro">身份状态</span>
        <span class="tag" :class="identity.tag">{{ identity.text }}</span></div>
      <div class="rp-cell"><span class="micro">融合得分</span>
        <span class="tnum rp-fusion">{{ fusionPct == null ? '—' : fusionPct + '%' }}</span></div>
      <div class="rp-cell"><span class="micro">风险等级</span>
        <span class="tag" :class="risk.tag">{{ risk.text }}</span></div>
    </div>
  </section>
</template>

<style scoped>
.rp { display: flex; flex-direction: column; height: 100%; overflow: hidden; }
.rp-live {
  margin-left: 8px; font-size: 9.5px; font-weight: 700; color: var(--color-danger);
  font-family: var(--font-mono); letter-spacing: .1em;
  padding: 1px 5px; border: 1px solid rgba(229,72,77,.4); border-radius: 4px;
}
.rp-tags { display: flex; gap: 6px; }

.rp-stage {
  position: relative; flex: 1; min-height: 0;
  background: var(--color-stage);
  background-image: linear-gradient(135deg, #0b1118, #141d27);
  overflow: hidden;
}
.rp-video {
  position: absolute; inset: 0; width: 100%; height: 100%;
  object-fit: cover; transition: opacity .3s;
}
.rp-nosig {
  position: absolute; inset: 0; display: grid; place-items: center;
  color: #4a6378; font-family: var(--font-mono); font-size: 13px; letter-spacing: .1em;
}
.rp-rec {
  position: absolute; top: 12px; left: 12px;
  display: flex; align-items: center; gap: 6px;
  font-family: var(--font-mono); font-size: 10px; color: #ff6b70;
  letter-spacing: .12em; padding: 3px 8px; border-radius: 5px;
  background: rgba(0,0,0,.35); backdrop-filter: blur(4px);
}
.rp-rec-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--color-danger); animation: pulseDot 1.4s infinite; }

.rp-count {
  position: absolute; top: 12px; right: 12px;
  font-family: var(--font-mono); font-size: 10px; color: #9fb8cc; letter-spacing: .1em;
  padding: 3px 8px; border-radius: 5px; background: rgba(0,0,0,.35); backdrop-filter: blur(4px);
}

.rp-foot { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid var(--color-line); }
.rp-cell { padding: 9px 14px; display: flex; flex-direction: column; gap: 3px; border-right: 1px solid var(--color-line); }
.rp-cell:last-child { border-right: none; }
.rp-cell .tnum, .rp-cell .tag { align-self: flex-start; font-size: 14px; font-weight: 700; color: var(--color-text); }
.rp-fusion { color: var(--color-success); }
</style>
