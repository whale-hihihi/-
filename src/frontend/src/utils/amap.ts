/**
 * 高德地图 JS API 懒加载器。
 *
 * 设计：按需注入 <script>，单例 Promise，避免在 index.html 全局引入。
 * Key / 安全密钥从 Vite 环境变量读取（见 .env.example）：
 *   VITE_AMAP_KEY        必填，「Web端(JS API)」平台 Key
 *   VITE_AMAP_SECURITY   选填，2.0 安全密钥（非 localhost 部署建议填）
 *
 * 未配置 Key 时 hasAmapKey() 返回 false，调用方应回退到示意图占位。
 */
declare global {
  interface Window {
    // 高德 JS API 无官方类型；这里用 any，使用处也以 any 处理。
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    AMap?: any
    _AMapSecurityConfig?: { securityJsCode: string }
  }
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let amapPromise: Promise<any> | null = null

export function hasAmapKey(): boolean {
  return !!import.meta.env.VITE_AMAP_KEY
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function loadAmap(): Promise<any> {
  if (typeof window !== 'undefined' && window.AMap) return Promise.resolve(window.AMap)
  if (amapPromise) return amapPromise

  const key = import.meta.env.VITE_AMAP_KEY
  const security = import.meta.env.VITE_AMAP_SECURITY

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  amapPromise = new Promise<any>((resolve, reject) => {
    if (!key) {
      reject(new Error('VITE_AMAP_KEY 未配置'))
      return
    }
    if (security) window._AMapSecurityConfig = { securityJsCode: security }

    const s = document.createElement('script')
    s.src = `https://webapi.amap.com/maps?v=2.0&key=${encodeURIComponent(key)}&plugin=AMap.Scale`
    s.async = true
    let settled = false

    s.onload = () => {
      if (window.AMap) {
        settled = true
        resolve(window.AMap)
        return
      }
      // SDK 异步定义 window.AMap，轮询等待（最多 ~5s）
      let tries = 0
      const timer = setInterval(() => {
        if (window.AMap) {
          clearInterval(timer)
          settled = true
          resolve(window.AMap)
        } else if (++tries > 50) {
          clearInterval(timer)
          if (!settled) reject(new Error('高德地图初始化超时'))
        }
      }, 100)
    }
    s.onerror = () => {
      if (!settled) reject(new Error('高德地图 JS API 加载失败（检查网络 / Key）'))
    }

    document.head.appendChild(s)
  })

  return amapPromise
}
