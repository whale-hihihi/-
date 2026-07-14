/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** 高德地图「Web端(JS API)」平台 Key。地图点击坐标(GCJ-02)在前端转 WGS-84 后再存航点。 */
  readonly VITE_AMAP_KEY?: string
  /** 高德 JS API 2.0 安全密钥（非 localhost 部署建议填）。 */
  readonly VITE_AMAP_SECURITY?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
