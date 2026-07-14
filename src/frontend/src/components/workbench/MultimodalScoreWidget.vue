<script setup lang="ts">
import { computed } from 'vue'
import type { ModalityKey, MultimodalScore } from '@/types'

const props = defineProps<{ score?: MultimodalScore | null }>()

const ROWS: { key: ModalityKey; label: string }[] = [
  { key: 'gait', label: '步态识别' },
  { key: 'face', label: '人脸识别' },
  { key: 'body', label: '体型特征' },
  { key: 'thermal', label: '热成像匹配' },
]

const hasData = computed(() => !!props.score && typeof props.score.fusion === 'number')
const fusionPct = computed(() => Math.round((props.score?.fusion ?? 0) * 100))

const decisionTag = computed(() => {
  const d = props.score?.decision
  if (d === 'AUTHORIZED') return { cls: 'safe', text: '已授权' }
  if (d === 'REJECTED') return { cls: 'critical', text: '已拒绝' }
  return { cls: 'neutral', text: '待定' }
})

function pct(v: number | null | undefined) {
  if (v == null) return null
  return Math.max(0, Math.min(100, Math.round(v * 100)))
}
function rowClass(v: number | null | undefined) {
  const p = pct(v)
  if (p == null) return ''
  if (p >= 75) return 'success'
  if (p >= 50) return ''
  if (p >= 30) return 'warn'
  return 'danger'
}
</script>

<template>
  <div class="panel sb-mod rise" style="animation-delay:.12s">
    <div class="panel-header">
      <div class="panel-title"><span class="pip"></span>多模态身份评分</div>
      <span v-if="hasData" class="tag" :class="decisionTag.cls">{{ decisionTag.text }}</span>
    </div>

    <div v-if="hasData" class="msw-body">
      <div class="msw-fusion">
        <div class="msw-ring" :style="{ '--p': fusionPct }">
          <svg viewBox="0 0 80 80">
            <circle cx="40" cy="40" r="34" class="track" />
            <circle cx="40" cy="40" r="34" class="val" :stroke-dasharray="`${(fusionPct / 100) * 213.6} 213.6`" />
          </svg>
          <div class="msw-ring-num"><span class="tnum">{{ fusionPct }}</span><span class="pct">%</span></div>
        </div>
        <div class="msw-meta">
          <span class="micro">融合得分</span>
          <span class="msw-name">{{ score?.best_match?.name || '未匹配' }}</span>
          <span v-if="score?.best_match?.score != null" class="tnum msw-ms">匹配 {{ Math.round(score.best_match.score * 100) }}%</span>
        </div>
      </div>

      <div class="msw-rows">
        <div v-for="r in ROWS" :key="r.key" class="msw-row">
          <span class="msw-label">{{ r.label }}</span>
          <span class="bar" :class="rowClass(score?.scores[r.key])">
            <i :style="{ width: (pct(score?.scores[r.key]) ?? 0) + '%' }"></i>
          </span>
          <span class="tnum msw-val">{{ pct(score?.scores[r.key]) == null ? '—' : pct(score?.scores[r.key]) + '%' }}</span>
        </div>
      </div>
    </div>

    <div v-else class="msw-empty">
      <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" opacity=".45">
        <path d="M3 12h4l2 5 4-12 2 7h6" stroke-linecap="round" stroke-linejoin="round" />
      </svg>
      <span>多模态数据源未连接</span>
      <small class="micro">等待狗端融合节点推送 multimodal_score</small>
    </div>
  </div>
</template>

<style scoped>
.msw-body { padding: 12px 16px; display: flex; gap: 16px; height: calc(100% - 44px); }
.msw-fusion { display: flex; flex-direction: column; align-items: center; gap: 6px; flex: none; width: 96px; }
.msw-ring { position: relative; width: 84px; height: 84px; }
.msw-ring svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.msw-ring .track { fill: none; stroke: var(--color-inset); stroke-width: 7; }
.msw-ring .val { fill: none; stroke: var(--color-success); stroke-width: 7; stroke-linecap: round; transition: stroke-dasharray .7s cubic-bezier(.22,.61,.36,1); }
.msw-ring-num { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }
.msw-ring-num .tnum { font-size: 24px; font-weight: 700; color: var(--color-text); }
.msw-ring-num .pct { font-size: 12px; color: var(--color-muted); margin-left: 1px; align-self: flex-start; margin-top: 8px; }
.msw-meta { text-align: center; display: flex; flex-direction: column; gap: 1px; }
.msw-name { font-size: 13px; font-weight: 700; color: var(--color-text); }
.msw-ms { font-size: 11px; color: var(--color-success); }

.msw-rows { flex: 1; display: flex; flex-direction: column; justify-content: space-between; gap: 6px; }
.msw-row { display: grid; grid-template-columns: 64px 1fr 34px; align-items: center; gap: 8px; }
.msw-label { font-size: 11px; color: var(--color-text-2); }
.msw-val { font-size: 11px; color: var(--color-text); text-align: right; font-weight: 600; }

.msw-empty {
  height: calc(100% - 44px); display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 5px;
  text-align: center; color: var(--color-muted); font-size: 12px;
}
.msw-empty small { font-size: 9px; }
</style>
