<script setup lang="ts">
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { useAuthStore } from '@/stores/auth'
import { useWsStore } from '@/stores/websocket'

const router = useRouter()
const auth = useAuthStore()
const ws = useWsStore()

const username = ref('')
const password = ref('')
const error = ref('')
const loading = ref(false)

async function handleLogin() {
  error.value = ''
  loading.value = true
  const ok = await auth.login(username.value, password.value)
  loading.value = false
  if (ok) {
    ws.connect()
    router.push('/')
  } else {
    error.value = '认证失败：用户名或密码错误'
  }
}
</script>

<template>
  <div class="lg app-field">
    <div class="lg-left">
      <div class="lg-brand">
        <div class="lg-logo">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6">
            <circle cx="7" cy="7" r="2.2" /><circle cx="17" cy="7" r="2.2" />
            <path d="M5 12l2 6M19 12l-2 6M9 9h6M9.5 16h5" stroke-linecap="round" />
          </svg>
        </div>
        <div>
          <div class="lg-title">基于机器狗的</div>
          <div class="lg-title">多模态身份验证与非法入侵检测系统</div>
        </div>
      </div>
      <div class="lg-tagline">Unitree Go2 · 自主巡逻 · 多模态融合识别</div>
      <div class="lg-feats">
        <div class="lg-feat"><span class="status-dot online"></span>步态 / 人脸 / 体型 / 热成像 四模态融合</div>
        <div class="lg-feat"><span class="status-dot online"></span>实时入侵检测与电子围栏告警</div>
        <div class="lg-feat"><span class="status-dot online"></span>路线规划与自主巡逻执行</div>
      </div>
    </div>

    <div class="lg-right">
      <div class="panel lg-card rise">
        <div class="panel-header">
          <div class="panel-title"><span class="pip"></span>身份认证</div>
          <span class="micro">AUTH v2.1</span>
        </div>
        <div class="panel-body">
          <form @submit.prevent="handleLogin" class="space-y-4">
            <div>
              <label class="lg-label">操作员代号</label>
              <input v-model="username" type="text" class="input" placeholder="OPERATOR ID" autocomplete="username" required />
            </div>
            <div>
              <label class="lg-label">访问密钥</label>
              <input v-model="password" type="password" class="input" placeholder="ACCESS KEY" autocomplete="current-password" required />
            </div>

            <div v-if="error" class="lg-error">{{ error }}</div>

            <button type="submit" class="btn primary lg-submit" :disabled="loading">
              <svg v-if="loading" class="animate-spin w-4 h-4" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="3" opacity="0.3" />
                <path d="M12 2a10 10 0 019.95 9" stroke="currentColor" stroke-width="3" stroke-linecap="round" />
              </svg>
              {{ loading ? '验证中…' : '进入监控工作台' }}
            </button>
          </form>

          <div class="lg-foot">
            <span class="micro">SECURITY · CONFIDENTIAL</span>
            <span class="lg-online"><span class="status-dot online"></span>SYSTEM ONLINE</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.lg { min-height: 100vh; display: grid; grid-template-columns: 1.1fr 1fr; align-items: center; gap: 40px; padding: 0 8%; }
.lg-left { display: flex; flex-direction: column; gap: 18px; }
.lg-brand { display: flex; align-items: center; gap: 14px; }
.lg-logo {
  width: 52px; height: 52px; border-radius: 14px; flex: none; display: grid; place-items: center;
  color: #fff; background: linear-gradient(135deg, var(--color-primary), var(--color-cyan));
  box-shadow: 0 8px 24px rgba(29,140,248,.3);
}
.lg-title { font-size: 22px; font-weight: 800; line-height: 1.25; color: var(--color-text); letter-spacing: .02em; }
.lg-tagline { font-family: var(--font-mono); font-size: 12px; color: var(--color-primary); letter-spacing: .08em; }
.lg-feats { display: flex; flex-direction: column; gap: 9px; margin-top: 6px; }
.lg-feat { display: flex; align-items: center; gap: 8px; font-size: 13.5px; color: var(--color-text-2); }

.lg-right { display: flex; justify-content: center; }
.lg-card { width: 100%; max-width: 380px; }
.lg-label { display: block; font-size: 11px; color: var(--color-text-2); margin-bottom: 6px; font-family: var(--font-mono); letter-spacing: .08em; text-transform: uppercase; }
.lg-error { color: var(--color-danger); font-size: 12px; padding: 8px 12px; border-radius: 7px; background: rgba(229,72,77,.08); border: 1px solid rgba(229,72,77,.25); }
.lg-submit { width: 100%; padding: 11px; margin-top: 4px; }
.lg-foot { display: flex; align-items: center; justify-content: space-between; margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--color-line); }
.lg-online { display: flex; align-items: center; gap: 6px; font-family: var(--font-mono); font-size: 10px; color: var(--color-success); }

.space-y-4 > * + * { margin-top: 16px; }
@media (max-width: 880px) { .lg { grid-template-columns: 1fr; padding: 5%; } .lg-left { order: 2; } }
</style>
