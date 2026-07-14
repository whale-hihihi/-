import asyncio
import json
import logging
import os
import time as _time
import uuid
from collections import deque
from dataclasses import dataclass

import websockets

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("comm_server")

# ── Threat classification: gRPC (primary) + inline fallback ──

_ai_channel = None
_ai_stub = None
_ai_pb2 = None
_ai_available = False

# Inline fallback rules (used when ai_server is unreachable)
_LABEL_TO_TYPE = {
    "person": "INTRUSION", "human": "INTRUSION",
    "vehicle": "SUSPICIOUS_VEHICLE", "car": "SUSPICIOUS_VEHICLE",
    "truck": "SUSPICIOUS_VEHICLE", "bus": "SUSPICIOUS_VEHICLE",
    "motorcycle": "SUSPICIOUS_VEHICLE", "bicycle": "SUSPICIOUS_VEHICLE",
    "fire": "FIRE", "smoke": "FIRE", "flame": "FIRE",
    "animal": "WILDLIFE", "dog": "WILDLIFE", "cat": "WILDLIFE",
    "obstacle": "OBSTACLE", "debris": "OBSTACLE",
}
_LABEL_RISK = {
    "person": 0.7, "human": 0.7,
    "fire": 0.95, "smoke": 0.85, "flame": 0.95,
    "vehicle": 0.5, "car": 0.5, "truck": 0.5, "bus": 0.5,
    "motorcycle": 0.4, "bicycle": 0.3,
    "animal": 0.2, "dog": 0.15, "cat": 0.1,
    "obstacle": 0.3, "debris": 0.25,
}


async def _init_ai_grpc():
    global _ai_channel, _ai_stub, _ai_pb2, _ai_available
    try:
        import grpc
        from src.grpc_stubs import threat_assessment_pb2 as pb2
        from src.grpc_stubs import threat_assessment_pb2_grpc as pb2_grpc

        _ai_pb2 = pb2
        ai_url = os.environ.get("AI_SERVER_URL", "localhost:50051")
        _ai_channel = grpc.aio.insecure_channel(ai_url)
        _ai_stub = pb2_grpc.ThreatAssessmentStub(_ai_channel)
        await _ai_stub.ClassifyThreat(pb2.ThreatRequest(
            threat_id="health-check", class_label="test", confidence=0.0
        ), timeout=3)
        _ai_available = True
        logger.info(f"AI server gRPC connected: {ai_url}")
    except Exception as e:
        _ai_available = False
        logger.warning(f"AI server unavailable, using inline classification: {e}")


def _classify_inline(det: dict) -> dict:
    label = det.get("class_label", "").lower().strip()
    confidence = det.get("confidence", 0.0)
    base_risk = _LABEL_RISK.get(label, 0.3)
    risk_score = round(confidence * base_risk, 3)
    threat_type = _LABEL_TO_TYPE.get(label, "UNKNOWN")
    combined = confidence * base_risk
    if combined >= 0.7:
        level = "CRITICAL"
    elif combined >= 0.5:
        level = "HIGH"
    elif combined >= 0.3:
        level = "MEDIUM"
    else:
        level = "LOW"
    det["threat_type"] = threat_type
    det["risk_score"] = risk_score
    det["threat_level"] = level
    return det


async def _classify_detection(det: dict) -> dict:
    if _ai_available and _ai_stub is not None and _ai_pb2 is not None:
        try:
            label = det.get("class_label", "").lower().strip()
            confidence = det.get("confidence", 0.0)
            det_id = str(det.get("class_id", 0))
            resp = await _ai_stub.ClassifyThreat(_ai_pb2.ThreatRequest(
                threat_id=det_id, class_label=label, confidence=confidence
            ), timeout=2)
            level_resp = await _ai_stub.AssessThreatLevel(_ai_pb2.ThreatRequest(
                threat_id=det_id, class_label=label, confidence=confidence
            ), timeout=2)
            det["threat_type"] = resp.threat_type
            det["risk_score"] = round(resp.risk_score, 3)
            det["threat_level"] = level_resp.threat_level
            return det
        except Exception as e:
            logger.debug(f"gRPC classification failed, falling back to inline: {e}")
            return _classify_inline(det)
    return _classify_inline(det)


# Optional Redis caching
redis_client = None
try:
    import redis.asyncio as aioredis

    async def init_redis():
        global redis_client
        url = os.environ.get("REDIS_URL", "redis://:redis_pass_2026@localhost:6379/0")
        try:
            redis_client = await aioredis.from_url(url, decode_responses=True)
            await redis_client.ping()
            logger.info("Redis connected")
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}")
            redis_client = None
except ImportError:
    logger.warning("redis package not installed, caching disabled")

# Optional MongoDB for telemetry persistence
mongo_db = None
try:
    from motor.motor_asyncio import AsyncIOMotorClient

    async def init_mongo():
        global mongo_db
        uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
        db_name = os.environ.get("MONGO_DATABASE", "go2_patrol")
        try:
            client = AsyncIOMotorClient(uri)
            mongo_db = client[db_name]
            await mongo_db.command("ping")
            # Ensure indexes
            await mongo_db.telemetry_records.create_index([("dog_id", 1), ("timestamp", -1)])
            await mongo_db.detection_records.create_index([("dog_id", 1), ("timestamp", -1)])
            await mongo_db.multimodal_score_records.create_index([("dog_id", 1), ("timestamp", -1)])
            logger.info("MongoDB connected")
        except Exception as e:
            logger.warning(f"MongoDB unavailable: {e}")
            mongo_db = None
except ImportError:
    logger.warning("motor package not installed, MongoDB logging disabled")


@dataclass
class Client:
    ws: websockets.WebSocketServerProtocol
    client_type: str
    client_id: str


class WebSocketHub:
    MAX_HISTORY = 200

    def __init__(self):
        self.dog_connections: dict[str, Client] = {}
        self.browser_connections: dict[str, Client] = {}
        self.recent_alerts: deque = deque(maxlen=self.MAX_HISTORY)
        self.latest_telemetry: dict[str, dict] = {}  # dog_id -> last telemetry

    async def register(self, client: Client):
        if client.client_type == "dog":
            self.dog_connections[client.client_id] = client
            logger.info(f"Dog connected: {client.client_id}")
        else:
            self.browser_connections[client.client_id] = client
            logger.info(f"Browser connected: {client.client_id}")
            # Send cached state to new browser
            await self._send_cached_state(client)

    async def unregister(self, client: Client):
        if client.client_type == "dog":
            self.dog_connections.pop(client.client_id, None)
            logger.info(f"Dog disconnected: {client.client_id}")
        else:
            self.browser_connections.pop(client.client_id, None)
            logger.info(f"Browser disconnected: {client.client_id}")

    async def broadcast_to_browsers(self, message: dict):
        self._cache_message(message)
        raw = json.dumps(message)
        stale = []
        for cid, client in self.browser_connections.items():
            try:
                await client.ws.send(raw)
            except websockets.ConnectionClosed:
                stale.append(cid)
        for cid in stale:
            self.browser_connections.pop(cid, None)

    async def send_to_dog(self, dog_id: str, message: dict):
        client = self.dog_connections.get(dog_id)
        if client:
            try:
                await client.ws.send(json.dumps(message))
            except websockets.ConnectionClosed:
                self.dog_connections.pop(dog_id, None)

    def _cache_message(self, message: dict):
        msg_type = message.get("type")
        if msg_type == "telemetry":
            dog_id = message.get("dog_id", "")
            self.latest_telemetry[dog_id] = message
        elif msg_type == "alert":
            self.recent_alerts.append(message)
        if redis_client is not None:
            asyncio.create_task(self._cache_to_redis(message))
        if mongo_db is not None and msg_type in ("telemetry", "detection", "task_progress", "multimodal_score"):
            asyncio.create_task(self._write_to_mongo(message))

    async def _cache_to_redis(self, message: dict):
        try:
            msg_type = message.get("type")
            raw = json.dumps(message)
            if msg_type == "telemetry":
                dog_id = message.get("dog_id", "unknown")
                await redis_client.setex(f"telemetry:{dog_id}", 60, raw)
            elif msg_type == "alert":
                await redis_client.lpush("alerts:recent", raw)
                await redis_client.ltrim("alerts:recent", 0, self.MAX_HISTORY - 1)
            elif msg_type == "multimodal_score":
                # 缓存每个狗最新的多模态融合分，供新浏览器初始拉取 / app_server 查询
                dog_id = message.get("dog_id", "unknown")
                await redis_client.setex(f"multimodal_score:{dog_id}", 60, raw)
        except Exception as e:
            logger.warning(f"Redis cache error: {e}")

    async def _write_to_mongo(self, message: dict):
        try:
            msg_type = message.get("type")
            dog_id = message.get("dog_id", "unknown")
            data = message.get("data", {})
            import time
            doc = {
                "dog_id": dog_id,
                "timestamp": time.time(),
                "data": data,
            }
            if msg_type == "telemetry":
                doc["type"] = "telemetry"
                await mongo_db.telemetry_records.insert_one(doc)
            elif msg_type == "detection":
                doc["type"] = "detection"
                await mongo_db.detection_records.insert_one(doc)
            elif msg_type == "task_progress":
                doc["type"] = "task_progress"
                doc["task_id"] = message.get("task_id")
                await mongo_db.patrol_execution_logs.insert_one(doc)
            elif msg_type == "multimodal_score":
                # 多模态融合分时序记录（狗端 fusion 节点产出）
                doc["type"] = "multimodal_score"
                await mongo_db.multimodal_score_records.insert_one(doc)
        except Exception as e:
            logger.warning(f"MongoDB write error: {e}")

    async def _send_cached_state(self, client: Client):
        """Send cached telemetry + recent alerts to newly connected browser."""
        # Latest telemetry for each dog
        for dog_id, telemetry in self.latest_telemetry.items():
            try:
                await client.ws.send(json.dumps(telemetry))
            except websockets.ConnectionClosed:
                return
        # Recent alerts
        for alert in self.recent_alerts:
            try:
                await client.ws.send(json.dumps(alert))
            except websockets.ConnectionClosed:
                return
        # Send dog status summary
        if self.dog_connections:
            status_msg = {
                "type": "dog_status",
                "data": [
                    {
                        "id": dog_id,
                        "status": "online",
                        "lastSeen": telemetry.get("data", {}).get("lastSeen", ""),
                    }
                    for dog_id, telemetry in self.latest_telemetry.items()
                ],
            }
            try:
                await client.ws.send(json.dumps(status_msg))
            except websockets.ConnectionClosed:
                return


hub = WebSocketHub()


async def handler(websocket: websockets.WebSocketServerProtocol):
    client_type = "browser"
    client_id = "unknown"

    try:
        async for raw in websocket:
            msg = json.loads(raw)

            if msg.get("type") == "register":
                client_type = msg.get("client_type", "browser")
                client_id = msg.get("client_id", "unknown")
                client = Client(ws=websocket, client_type=client_type, client_id=client_id)
                await hub.register(client)
                await websocket.send(json.dumps({"type": "register_ack", "status": "ok"}))
                continue

            if msg.get("type") == "ping":
                await websocket.send(json.dumps({"type": "pong"}))
                continue

            # Dog telemetry -> broadcast to browsers
            if client_type == "dog" and msg.get("type") in ("telemetry", "detection", "task_progress", "alert", "lidar_scan", "multimodal_score"):
                msg["dog_id"] = client_id

                # Enrich detections with threat classification
                if msg.get("type") == "detection":
                    detections = msg.get("data", {}).get("detections", [])
                    significant = False
                    for det in detections:
                        await _classify_detection(det)
                        if det.get("threat_level") in ("CRITICAL", "HIGH"):
                            significant = True

                    # Auto-create alert for significant detections
                    if significant and redis_client is not None:
                        top = max(detections, key=lambda d: d.get("risk_score", 0))
                        alert_msg = {
                            "type": "alert",
                            "dog_id": client_id,
                            "data": {
                                "alert_id": str(uuid.uuid4()),
                                "alert_level": top.get("threat_level", "MEDIUM"),
                                "threat_type": top.get("threat_type", "UNKNOWN"),
                                "message": f"检测到{top.get('class_label', '未知目标')}, 置信度 {top.get('confidence', 0):.0%}",
                                "dog_id": client_id,
                                "created_at": _time.strftime("%Y-%m-%dT%H:%M:%S"),
                            },
                        }
                        await hub.broadcast_to_browsers(alert_msg)

                await hub.broadcast_to_browsers(msg)
                continue

            # Browser command -> forward to dog
            if client_type == "browser" and msg.get("type") in ("task_deploy", "task_cancel", "command"):
                target_dog = msg.get("dog_id")
                if target_dog:
                    await hub.send_to_dog(target_dog, msg)
                continue

    except websockets.ConnectionClosed:
        pass
    finally:
        client = Client(ws=websocket, client_type=client_type, client_id=client_id)
        await hub.unregister(client)


async def redis_subscriber():
    """Listen for commands from app_server via Redis pub/sub (resilient loop)."""
    if not redis_client:
        return
    while True:
        pubsub = None
        try:
            pubsub = redis_client.pubsub()
            await pubsub.subscribe("comm:command", "comm:broadcast")
            logger.info("Redis subscriber listening on comm:command / comm:broadcast")
            while True:
                message = await pubsub.get_message(timeout=1.0)
                if message is None or message.get("type") != "message":
                    continue
                data = json.loads(message["data"])
                channel = message.get("channel", "")
                if isinstance(channel, bytes):
                    channel = channel.decode()
                if channel == "comm:broadcast":
                    await hub.broadcast_to_browsers(data)
                    logger.info(f"Broadcast {data.get('type')} to browsers")
                else:
                    dog_id = data.get("dog_id")
                    if dog_id:
                        await hub.send_to_dog(dog_id, data)
                        logger.info(f"Forwarded {data.get('type')} to dog {dog_id}")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Redis subscriber error: {e} (reconnecting in 3s)")
        finally:
            if pubsub is not None:
                try:
                    await pubsub.close()
                except Exception:
                    pass
        await asyncio.sleep(3)


async def main():
    await init_redis()
    await init_mongo()
    await _init_ai_grpc()
    port = int(os.environ.get("COMM_PORT", "8001"))
    logger.info(f"Comm server starting on ws://0.0.0.0:{port}")
    async with websockets.serve(handler, "0.0.0.0", port):
        if redis_client is not None:
            asyncio.create_task(redis_subscriber())
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
