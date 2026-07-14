import axios from 'axios'
import { useAuthStore } from '@/stores/auth'

const api = axios.create({
  baseURL: '/api/v1',
  timeout: 10000,
})

let isRefreshing = false
let pendingRequests: Array<(token: string) => void> = []

api.interceptors.request.use((config) => {
  const auth = useAuthStore()
  if (auth.token) {
    config.headers.Authorization = `Bearer ${auth.token}`
  }
  return config
})

api.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error.config
    const url = originalRequest?.url || ''

    if (error.response?.status === 401 && !url.startsWith('/auth/login') && !url.startsWith('/auth/register') && !url.startsWith('/auth/refresh')) {
      if (!isRefreshing) {
        isRefreshing = true
        const auth = useAuthStore()
        const success = await auth.refresh()
        isRefreshing = false

        if (success) {
          pendingRequests.forEach(cb => cb(auth.token))
          pendingRequests = []
          originalRequest.headers.Authorization = `Bearer ${auth.token}`
          return api(originalRequest)
        } else {
          pendingRequests = []
          auth.logout()
          window.location.href = '/login'
          return Promise.reject(error)
        }
      }

      return new Promise((resolve) => {
        pendingRequests.push((token: string) => {
          originalRequest.headers.Authorization = `Bearer ${token}`
          resolve(api(originalRequest))
        })
      })
    }

    return Promise.reject(error)
  },
)

export default api
