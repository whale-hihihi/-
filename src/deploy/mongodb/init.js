// GO2 自主巡逻系统 MongoDB 初始化脚本
// 版本: V1.0

db = db.getSiblingDB('go2_patrol');

// ── 遥测记录 ──────────────────────────────────────
db.createCollection('telemetry_records');

db.telemetry_records.createIndex({ "dog_id": 1, "timestamp": -1 });
db.telemetry_records.createIndex({ "timestamp": 1 }, { expireAfterSeconds: 7776000 }); // TTL 90 天
db.telemetry_records.createIndex({ "task_id": 1 });

// ── 检测记录 ──────────────────────────────────────
db.createCollection('detection_records');

db.detection_records.createIndex({ "dog_id": 1, "timestamp": -1 });
db.detection_records.createIndex({ "timestamp": 1 }, { expireAfterSeconds: 7776000 }); // TTL 90 天
db.detection_records.createIndex({ "detections.class_label": 1 });

// ── 巡逻执行日志 ──────────────────────────────────
db.createCollection('patrol_execution_logs');

db.patrol_execution_logs.createIndex({ "task_id": 1, "timestamp": 1 });
db.patrol_execution_logs.createIndex({ "dog_id": 1, "timestamp": -1 });

// ── 视频片段 (GridFS 元数据) ─────────────────────
db.createCollection('video_clips');

db.video_clips.createIndex({ "dog_id": 1, "start_time": -1 });
db.video_clips.createIndex({ "related_alert_id": 1 });
db.video_clips.createIndex({ "start_time": 1 }, { expireAfterSeconds: 2592000 }); // TTL 30 天
