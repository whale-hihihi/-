<script setup lang="ts">
import { onMounted } from 'vue'
import HeaderBar from '@/components/workbench/HeaderBar.vue'
import ControlPanel from '@/components/workbench/ControlPanel.vue'
import RecognitionPanel from '@/components/workbench/RecognitionPanel.vue'
import MapPanel from '@/components/workbench/MapPanel.vue'
import StatusBar from '@/components/workbench/StatusBar.vue'
import { useWsStore } from '@/stores/websocket'
import { fetchPatrols } from '@/composables/useBackendApi'

// 挂载时拉取巡逻任务，供地图航线 / 任务模块显示（WS task_update 会增量刷新进度）
const ws = useWsStore()
onMounted(async () => {
  try {
    const patrols = await fetchPatrols()
    // 仅在 WS 尚未推送任务时用 REST 结果初始化，避免覆盖实时数据
    if (!ws.tasks.length && patrols.length) ws.tasks = patrols
  } catch { /* 后端不可用则保持空，不影响布局 */ }
})
</script>

<template>
  <div class="wb app-field">
    <HeaderBar class="wb-header" />
    <ControlPanel class="wb-side" />
    <RecognitionPanel class="wb-recognition" />
    <MapPanel class="wb-map" />
    <StatusBar class="wb-bottom" />
  </div>
</template>

<style scoped>
.wb {
  height: 100vh;
  padding: 12px;
  display: grid;
  grid-template-columns: 244px 1fr 1fr;
  grid-template-rows: 64px 1fr 204px;
  gap: 12px;
  box-sizing: border-box;
}
.wb-header { grid-column: 1 / 4; grid-row: 1; }
.wb-side { grid-column: 1; grid-row: 2 / 4; }
.wb-recognition { grid-column: 2; grid-row: 2; }
.wb-map { grid-column: 3; grid-row: 2; }
.wb-bottom { grid-column: 2 / 4; grid-row: 3; }

/* 紧凑屏：缩小侧栏与底栏 */
@media (max-height: 820px) {
  .wb { grid-template-rows: 60px 1fr 188px; }
}
</style>
