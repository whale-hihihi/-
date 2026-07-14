<script setup lang="ts">
import type { Detection } from '@/types'

const props = defineProps<{
  detections: Detection[]
}>()

function boxStyle(det: Detection) {
  const left = (det.x_center - det.width / 2) * 100
  const top = (det.y_center - det.height / 2) * 100
  const w = det.width * 100
  const h = det.height * 100

  const level = det.threat_level || 'LOW'
  let color = '#3b82f6' // blue
  if (level === 'CRITICAL') color = '#ef4444'
  else if (level === 'HIGH') color = '#f97316'
  else if (level === 'MEDIUM') color = '#eab308'

  return {
    left: `${left}%`,
    top: `${top}%`,
    width: `${w}%`,
    height: `${h}%`,
    borderColor: color,
    color: color,
  }
}

function label(det: Detection) {
  const pct = Math.round(det.confidence * 100)
  return `${det.class_label} ${pct}%`
}
</script>

<template>
  <div v-if="detections.length > 0" class="absolute inset-0 pointer-events-none z-10">
    <div
      v-for="(det, i) in detections"
      :key="i"
      class="absolute border-2"
      :style="boxStyle(det)"
    >
      <span
        class="absolute -top-5 left-0 text-[10px] font-mono px-1 whitespace-nowrap"
        :style="{ backgroundColor: boxStyle(det).borderColor, color: '#fff' }"
      >
        {{ label(det) }}
      </span>
    </div>
  </div>
</template>
