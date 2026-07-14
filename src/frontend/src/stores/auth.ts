import { defineStore } from 'pinia'
import { ref, computed } from 'vue'
import type { User } from '@/types'
import api from '@/composables/useApi'

export const useAuthStore = defineStore('auth', () => {
  const token = ref(localStorage.getItem('token') || '')
  const refreshToken = ref(localStorage.getItem('refresh_token') || '')
  const user = ref<User | null>(null)

  const isAuthenticated = computed(() => !!token.value)
  const isAdmin = computed(() => user.value?.role === 'admin')

  async function login(username: string, password: string) {
    try {
      const res = await api.post('/auth/login', { username, password })
      token.value = res.data.access_token
      refreshToken.value = res.data.refresh_token
      localStorage.setItem('token', res.data.access_token)
      localStorage.setItem('refresh_token', res.data.refresh_token)
      await fetchUser()
      return true
    } catch {
      return false
    }
  }

  function logout() {
    token.value = ''
    refreshToken.value = ''
    user.value = null
    localStorage.removeItem('token')
    localStorage.removeItem('refresh_token')
  }

  async function refresh() {
    if (!refreshToken.value) return false
    try {
      const res = await api.post('/auth/refresh', { refresh_token: refreshToken.value })
      token.value = res.data.access_token
      refreshToken.value = res.data.refresh_token
      localStorage.setItem('token', res.data.access_token)
      localStorage.setItem('refresh_token', res.data.refresh_token)
      return true
    } catch {
      return false
    }
  }

  async function fetchUser() {
    if (!token.value) return
    try {
      const res = await api.get('/auth/me')
      user.value = {
        id: res.data.id,
        username: res.data.username,
        role: res.data.role === 'ADMIN' ? 'admin' : res.data.role === 'COMMANDER' ? 'admin' : 'operator',
        lastLogin: res.data.last_login_at || new Date().toISOString(),
      }
    } catch {
      logout()
    }
  }

  return { token, refreshToken, user, isAuthenticated, isAdmin, login, logout, refresh, fetchUser }
})
