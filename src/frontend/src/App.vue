<script setup lang="ts">
import { onMounted, watch } from 'vue'
import { useAuthStore } from '@/stores/auth'
import { useWsStore } from '@/stores/websocket'
import { useDogsStore } from '@/stores/dogs'

const auth = useAuthStore()
const ws = useWsStore()
const dogsStore = useDogsStore()

async function initData() {
  if (auth.isAuthenticated) {
    await Promise.all([auth.fetchUser(), dogsStore.loadDogs()])
    ws.connect()
  } else {
    ws.disconnect()
  }
}

onMounted(initData)

watch(() => auth.isAuthenticated, (val) => {
  if (val) initData()
})
</script>

<template>
  <router-view />
</template>
