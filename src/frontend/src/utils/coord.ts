/**
 * 坐标系互转 + 距离工具。
 *
 * 背景：中国大陆地图（高德 / 百度 / 腾讯）出于合规要求，使用「火星坐标 GCJ-02」
 * 或「百度坐标 BD-09」；而 GPS 接收机、机器狗定位、后端存储用的是真实经纬度
 * WGS-84。两者在中国境内相差约 300~500 米，必须转换后才能混用，否则点位会整体偏移。
 *
 * 方向约定（本项目）：
 *   - 高德地图点击得到的点  →  统一转成 WGS-84 再存进巡逻航点（后端 / 狗 GPS 都认 WGS-84）
 *   - 存好的 WGS-84 航点 / 狗位置  →  渲染到高德地图时转回 GCJ-02
 *
 * 全部函数签名：(lng, lat) => [lng, lat]（经度在前、纬度在后，与高德一致）。
 */

const PI = 3.1415926535897932384626
const X_PI = (PI * 3000.0) / 180.0
const A = 6378245.0 // 克拉索夫斯基椭球长半轴（GCJ-02 采用）
const EE = 0.00669342162296594323 // 第一偏心率平方

export type LngLat = [number, number] // [lng, lat]

/** 中国境外不偏移（GCJ-02 仅在国内生效）。 */
function outOfChina(lng: number, lat: number): boolean {
  return lng < 72.004 || lng > 137.8347 || lat < 0.8293 || lat > 55.8271
}

function transformLat(x: number, y: number): number {
  let ret =
    -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * Math.sqrt(Math.abs(x))
  ret += ((20.0 * Math.sin(6.0 * x * PI) + 20.0 * Math.sin(2.0 * x * PI)) * 2.0) / 3.0
  ret += ((20.0 * Math.sin(y * PI) + 40.0 * Math.sin((y / 3.0) * PI)) * 2.0) / 3.0
  ret += ((160.0 * Math.sin((y / 12.0) * PI) + 320 * Math.sin((y * PI) / 30.0)) * 2.0) / 3.0
  return ret
}

function transformLng(x: number, y: number): number {
  let ret =
    300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * Math.sqrt(Math.abs(x))
  ret += ((20.0 * Math.sin(6.0 * x * PI) + 20.0 * Math.sin(2.0 * x * PI)) * 2.0) / 3.0
  ret += ((20.0 * Math.sin(x * PI) + 40.0 * Math.sin((x / 3.0) * PI)) * 2.0) / 3.0
  ret += ((150.0 * Math.sin((x / 12.0) * PI) + 300.0 * Math.sin((x / 30.0) * PI)) * 2.0) / 3.0
  return ret
}

/** WGS-84 → GCJ-02（高德）。正向公式，单次精确。用于：狗/航点 WGS-84 → 渲染到高德地图。 */
export function wgs84ToGcj02(lng: number, lat: number): LngLat {
  if (outOfChina(lng, lat)) return [lng, lat]
  let dLat = transformLat(lng - 105.0, lat - 35.0)
  let dLng = transformLng(lng - 105.0, lat - 35.0)
  const radLat = (lat / 180.0) * PI
  let magic = Math.sin(radLat)
  magic = 1 - EE * magic * magic
  const sqrtMagic = Math.sqrt(magic)
  dLat = (dLat * 180.0) / (((A * (1 - EE)) / (magic * sqrtMagic)) * PI)
  dLng = (dLng * 180.0) / ((A / sqrtMagic) * Math.cos(radLat) * PI)
  return [lng + dLng, lat + dLat]
}

/** GCJ-02（高德）→ WGS-84。逆向：迭代求解，收敛到亚毫米。用于：高德点击点 → 存进航点。 */
export function gcj02ToWgs84(lng: number, lat: number): LngLat {
  if (outOfChina(lng, lat)) return [lng, lat]
  let wgsLng = lng
  let wgsLat = lat
  let dLng = 0
  let dLat = 0
  for (let i = 0; i < 30; i++) {
    const [gL, gA] = wgs84ToGcj02(wgsLng, wgsLat)
    dLng = lng - gL
    dLat = lat - gA
    wgsLng += dLng
    wgsLat += dLat
    if (Math.abs(dLng) < 1e-9 && Math.abs(dLat) < 1e-9) break
  }
  return [wgsLng, wgsLat]
}

/** GCJ-02（高德）↔ BD-09（百度）。百度地图用，本项目暂用不到，备留。 */
export function gcj02ToBd09(lng: number, lat: number): LngLat {
  const z = Math.sqrt(lng * lng + lat * lat) + 0.00002 * Math.sin(lat * X_PI)
  const theta = Math.atan2(lat, lng) + 0.000003 * Math.cos(lng * X_PI)
  return [z * Math.cos(theta) + 0.0065, z * Math.sin(theta) + 0.006]
}
export function bd09ToGcj02(bdLng: number, bdLat: number): LngLat {
  const x = bdLng - 0.0065
  const y = bdLat - 0.006
  const z = Math.sqrt(x * x + y * y) - 0.00002 * Math.sin(y * X_PI)
  const theta = Math.atan2(y, x) - 0.000003 * Math.cos(x * X_PI)
  return [z * Math.cos(theta), z * Math.sin(theta)]
}

/** 两点 WGS-84 经纬度之间的球面距离（米），haversine 公式。用于路线长度估算。 */
export function haversineMeters(a: LngLat, b: LngLat): number {
  const R = 6371000
  const toRad = (d: number) => (d * PI) / 180.0
  const dLat = toRad(b[1] - a[1])
  const dLng = toRad(b[0] - a[0])
  const s1 = Math.sin(dLat / 2)
  const s2 = Math.sin(dLng / 2)
  const h = s1 * s1 + Math.cos(toRad(a[1])) * Math.cos(toRad(b[1])) * s2 * s2
  return 2 * R * Math.asin(Math.sqrt(h))
}
