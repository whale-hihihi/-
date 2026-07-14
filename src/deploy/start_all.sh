#!/bin/bash
# Go2 Patrol System — 一键启动所有服务
# 用法: ./start_all.sh [--with-dog] [--with-docker] [--with-webrtc]
#   --with-dog:    同时启动 dogside 服务 (需要 ROS2 + Go2 连接)
#   --with-docker: 先启动 Docker 数据库服务
#   --with-webrtc: 使用 WebRTC 摄像头流 (需要 --with-dog, 替代 UDP 组播)

set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="/tmp/go2-patrol"
PID_FILE="$LOG_DIR/pids"
mkdir -p "$LOG_DIR"

WITH_DOG=false
WITH_DOCKER=false
WITH_WEBRTC=false
GO2_IP="192.168.123.161"
for arg in "$@"; do
  [[ "$arg" == "--with-dog" ]] && WITH_DOG=true
  [[ "$arg" == "--with-docker" ]] && WITH_DOCKER=true
  [[ "$arg" == "--with-webrtc" ]] && WITH_WEBRTC=true
done

echo "=== Go2 Patrol System Launcher ==="
echo "Root: $ROOT"
echo "Logs: $LOG_DIR/"

wait_for_port() {
  local port=$1 name=$2 max=20 i=0
  while ! ss -tlnp | grep -q ":${port} " ; do
    i=$((i + 1))
    if [ $i -ge $max ]; then
      echo "  [WARN] $name (port $port) not ready after ${max}s"
      return 1
    fi
    sleep 1
  done
  echo "  [OK] $name ready on port $port"
  return 0
}

kill_service() {
  pkill -f "$1" 2>/dev/null || true
}

# Kill any existing instances
echo "[0] Stopping existing services..."
kill_service "comm_server/src/main.py"
kill_service "ai_server/src/main.py"
kill_service "uvicorn src.main:app"
kill_service "camera_streamer.py"
kill_service "webrtc_streamer.py"
kill_service "dds_web_bridge.py"
sleep 1

# Optional: Start Docker databases
if $WITH_DOCKER; then
  echo "[Docker] Starting databases..."
  docker compose -f "$ROOT/docker/docker-compose.yml" up -d
  sleep 3
fi

# 1. Comm Server (WebSocket relay)
echo "[1/5] Starting comm_server on :8001 ..."
python3 "$ROOT/backend/comm_server/src/main.py" > "$LOG_DIR/comm_server.log" 2>&1 &
echo "$!" >> "$PID_FILE"

# 2. App Server (FastAPI REST)
echo "[2/5] Starting app_server on :8000 ..."
python3 -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --app-dir "$ROOT/backend/app_server" > "$LOG_DIR/app_server.log" 2>&1 &
echo "$!" >> "$PID_FILE"

# 3. AI Server (gRPC threat classification)
echo "[3/5] Starting ai_server on :50051 ..."
python3 "$ROOT/backend/ai_server/src/main.py" > "$LOG_DIR/ai_server.log" 2>&1 &
echo "$!" >> "$PID_FILE"

# 4. Frontend (Vite dev server)
echo "[4/5] Starting frontend on :5173 ..."
(cd "$ROOT/frontend" && npx vite --host 0.0.0.0 --port 5173) > "$LOG_DIR/frontend.log" 2>&1 &
echo "$!" >> "$PID_FILE"

# Health checks
echo ""
echo "[Health] Waiting for services..."
wait_for_port 8001 "comm_server"
wait_for_port 8000 "app_server"
wait_for_port 50051 "ai_server" 10
wait_for_port 5173 "frontend"

if $WITH_DOG; then
  # 5a. Camera Streamer
  if $WITH_WEBRTC; then
    echo "[5a] Starting webrtc_streamer on :8080 (WebRTC → $GO2_IP) ..."
    python3 "$ROOT/dogside/webrtc_streamer.py" --ip "$GO2_IP" --port 8080 --fps 15 > "$LOG_DIR/camera_streamer.log" 2>&1 &
  else
    echo "[5a] Starting camera_streamer on :8080 (UDP multicast) ..."
    python3 "$ROOT/dogside/camera_streamer.py" --port 8080 --fps 15 > "$LOG_DIR/camera_streamer.log" 2>&1 &
  fi
  echo "$!" >> "$PID_FILE"
  wait_for_port 8080 "camera_streamer"

  # 5b. DDS-Web Bridge (needs ROS2 + Go2 connection)
  echo "[5b] Starting dds_web_bridge ..."
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash 2>/dev/null || true
  source "$ROOT/simulation/cyclonedds_ws/install/setup.bash" 2>/dev/null || true
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export ROS_DOMAIN_ID=0
  export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="ens33" priority="default" multicast="default" /></Interfaces></General></Domain></CycloneDDS>'

  (cd "$ROOT/dogside" && python3 dds_web_bridge.py --comm-url ws://127.0.0.1:8001 --dog-id go2-001) > "$LOG_DIR/dds_bridge.log" 2>&1 &
  echo "$!" >> "$PID_FILE"
  echo "  [OK] dds_web_bridge started"
fi

echo ""
echo "=== Services Started ==="
echo "  Frontend:     http://localhost:5173"
echo "  App Server:   http://localhost:8000/docs"
echo "  Comm Server:  ws://localhost:8001"
echo "  AI Server:    grpc://localhost:50051"
if $WITH_DOG; then
  echo "  Camera:       http://localhost:8080/stream"
fi
echo ""
echo "Logs: ls $LOG_DIR/"
echo "PIDs: cat $PID_FILE"
echo "Stop: pkill -F $PID_FILE 2>/dev/null; kill_service 'comm_server|ai_server|uvicorn|vite|camera_streamer|webrtc_streamer|dds_web_bridge'"
