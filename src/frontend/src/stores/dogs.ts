import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { Dog } from '@/types'
import { fetchDogs, createDog as apiCreateDog, deleteDog as apiDeleteDog } from '@/composables/useBackendApi'

export const useDogsStore = defineStore('dogs', () => {
  const dogs = ref<Dog[]>([])
  const connected = ref(false)

  async function loadDogs() {
    try {
      dogs.value = await fetchDogs()
    } catch {
      // API unavailable, keep existing data
    }
  }

  function updateDog(data: Partial<Dog> & { id: string }) {
    const idx = dogs.value.findIndex(d => d.id === data.id)
    if (idx >= 0) {
      dogs.value[idx] = { ...dogs.value[idx], ...data }
    }
  }

  function setDogs(list: Dog[]) {
    dogs.value = list
  }

  async function addDog(data: { name: string; serial_number?: string; ip_address?: string }) {
    const dog = await apiCreateDog(data)
    dogs.value.push(dog)
    return dog
  }

  async function removeDog(id: string) {
    await apiDeleteDog(id)
    dogs.value = dogs.value.filter(d => d.id !== id)
  }

  return { dogs, connected, updateDog, setDogs, loadDogs, addDog, removeDog }
})
