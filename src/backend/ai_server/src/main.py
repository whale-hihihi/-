import json
import logging
import os
import sys
import threading
import time
from concurrent import futures

import grpc

# Ensure ai_server/ is on sys.path so `from src import ...` works
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import threat_assessment_pb2 as pb2
from src import threat_assessment_pb2_grpc as pb2_grpc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai_server")

# ── Database-backed rule engine ──

class RuleEngine:
    REFRESH_INTERVAL = 60  # seconds

    def __init__(self):
        self.label_to_type: dict[str, str] = {}
        self.label_risk: dict[str, float] = {}
        self.type_descriptions: dict[str, str] = {}
        self.thresholds: list[tuple[float, str, str, str]] = []
        self._lock = threading.Lock()
        self._engine = None
        self._db_ok = False
        self._init_db()
        self.load_rules()
        # Background refresh
        t = threading.Thread(target=self._refresh_loop, daemon=True)
        t.start()

    def _init_db(self):
        try:
            from sqlalchemy import create_engine, text
            url = os.environ.get(
                "AI_DB_URL",
                "mysql+pymysql://patrol_admin:patrol_pass_2026@localhost:3306/go2_patrol",
            )
            self._engine = create_engine(url, pool_pre_ping=True, pool_recycle=1800)
            self._db_ok = True
            logger.info("Rule engine DB connection ready")
        except Exception as e:
            logger.warning(f"Rule engine DB unavailable, using defaults: {e}")
            self._db_ok = False

    def load_rules(self):
        defaults = self._defaults()
        if not self._db_ok:
            with self._lock:
                self.label_to_type = defaults["label_to_type"]
                self.label_risk = defaults["label_risk"]
                self.type_descriptions = defaults["type_descriptions"]
                self.thresholds = defaults["thresholds"]
            return

        try:
            from sqlalchemy import text
            with self._engine.connect() as conn:
                rows = conn.execute(
                    text("SELECT rule_type, rule_condition, rule_action, is_active "
                         "FROM threat_rules WHERE is_active = 1 ORDER BY priority DESC")
                ).fetchall()
        except Exception as e:
            logger.warning(f"Failed to load rules from DB: {e}")
            with self._lock:
                self.label_to_type = defaults["label_to_type"]
                self.label_risk = defaults["label_risk"]
                self.type_descriptions = defaults["type_descriptions"]
                self.thresholds = defaults["thresholds"]
            return

        label_to_type = dict(defaults["label_to_type"])
        label_risk = dict(defaults["label_risk"])
        type_descriptions = dict(defaults["type_descriptions"])
        thresholds = list(defaults["thresholds"])

        for row in rows:
            rule_type, condition_str, action_str, _ = row
            try:
                condition = json.loads(condition_str) if isinstance(condition_str, str) else condition_str
                action = json.loads(action_str) if isinstance(action_str, str) else action_str
            except (json.JSONDecodeError, TypeError):
                continue

            if rule_type == "classification":
                label = condition.get("class_label", "").lower().strip()
                if label and "threat_type" in action:
                    label_to_type[label] = action["threat_type"]
                if label and "description" in action:
                    type_descriptions[action.get("threat_type", "UNKNOWN")] = action["description"]

            elif rule_type == "risk":
                label = condition.get("class_label", "").lower().strip()
                if label and "risk_score" in action:
                    label_risk[label] = float(action["risk_score"])

            elif rule_type == "threshold":
                if "levels" in action:
                    thresholds = []
                    for lvl in action["levels"]:
                        thresholds.append((
                            float(lvl.get("min_combined", 0)),
                            lvl.get("level", "LOW"),
                            lvl.get("reasoning", ""),
                            lvl.get("action", ""),
                        ))
                    thresholds.sort(key=lambda x: -x[0])

        with self._lock:
            self.label_to_type = label_to_type
            self.label_risk = label_risk
            self.type_descriptions = type_descriptions
            self.thresholds = thresholds

        logger.info(f"Rules loaded: {len(label_to_type)} classifications, "
                     f"{len(label_risk)} risk scores, {len(thresholds)} thresholds")

    def _refresh_loop(self):
        while True:
            time.sleep(self.REFRESH_INTERVAL)
            self.load_rules()

    @staticmethod
    def _defaults():
        return {
            "label_to_type": {
                "person": "INTRUSION", "human": "INTRUSION",
                "vehicle": "SUSPICIOUS_VEHICLE", "car": "SUSPICIOUS_VEHICLE",
                "fire": "FIRE", "smoke": "FIRE", "flame": "FIRE",
                "animal": "WILDLIFE", "dog": "WILDLIFE", "cat": "WILDLIFE",
                "obstacle": "OBSTACLE", "debris": "OBSTACLE",
            },
            "label_risk": {
                "person": 0.7, "human": 0.7,
                "fire": 0.95, "smoke": 0.85, "flame": 0.95,
                "vehicle": 0.5, "car": 0.5,
                "animal": 0.2, "dog": 0.15, "cat": 0.1,
                "obstacle": 0.3, "debris": 0.25,
            },
            "type_descriptions": {
                "INTRUSION": "检测到人员入侵",
                "SUSPICIOUS_VEHICLE": "检测到可疑车辆",
                "FIRE": "检测到火灾/烟雾",
                "WILDLIFE": "检测到动物活动",
                "OBSTACLE": "检测到路径障碍物",
                "UNKNOWN": "未知威胁类型",
            },
            "thresholds": [
                (0.7, "CRITICAL", "高置信度+高风险类别", "立即派遣拦截"),
                (0.5, "HIGH", "中高置信度检测", "通知指挥员评估"),
                (0.3, "MEDIUM", "中等置信度", "持续监控并记录"),
                (0.0, "LOW", "低置信度检测", "记录归档"),
            ],
        }


rules = RuleEngine()


def _assess_level(confidence: float, base_risk: float) -> tuple[str, str, str]:
    combined = confidence * base_risk
    with rules._lock:
        for min_val, level, reasoning, action in rules.thresholds:
            if combined >= min_val:
                return level, reasoning, action
    return "LOW", "低置信度检测", "记录归档"


class ThreatAssessmentServicer(pb2_grpc.ThreatAssessmentServicer):

    def ClassifyThreat(self, request, context):
        label = (request.class_label or "").lower().strip()
        with rules._lock:
            threat_type = rules.label_to_type.get(label, "UNKNOWN")
            base_risk = rules.label_risk.get(label, 0.3)
            description = rules.type_descriptions.get(threat_type, "未知威胁")
        risk_score = round(request.confidence * base_risk, 3)

        logger.info(f"ClassifyThreat: {label} → {threat_type} (risk={risk_score})")

        return pb2.ThreatClassification(
            threat_id=request.threat_id,
            threat_type=threat_type,
            risk_score=risk_score,
            description=description,
        )

    def AssessThreatLevel(self, request, context):
        label = (request.class_label or "").lower().strip()
        with rules._lock:
            base_risk = rules.label_risk.get(label, 0.3)
        level, reasoning, action = _assess_level(request.confidence, base_risk)

        logger.info(f"AssessThreatLevel: {label} → {level} (conf={request.confidence:.2f})")

        return pb2.ThreatLevelAssessment(
            threat_id=request.threat_id,
            threat_level=level,
            confidence=round(request.confidence, 3),
            reasoning=reasoning,
            recommended_action=action,
        )

    def DetectAnomaly(self, request, context):
        samples = list(request.samples)
        is_anomalous = False
        anomaly_type = ""
        description = "行为正常"
        score = 0.0

        if len(samples) < 2:
            return pb2.AnomalyResponse(
                dog_id=request.dog_id,
                is_anomalous=False,
                anomaly_type="",
                anomaly_score=0.0,
                description="样本不足，无法分析",
            )

        # Check for loitering (staying in one area)
        lats = [s.latitude for s in samples]
        lons = [s.longitude for s in samples]
        lat_range = max(lats) - min(lats)
        lon_range = max(lons) - min(lons)
        if lat_range < 0.0001 and lon_range < 0.0001 and len(samples) >= 5:
            is_anomalous = True
            anomaly_type = "loitering"
            score = 0.6
            description = f"设备在区域内长时间停留 ({len(samples)}个采样点)"
        else:
            # Check speed anomalies
            speeds = [s.speed_mps for s in samples]
            avg_speed = sum(speeds) / len(speeds) if speeds else 0
            max_speed = max(speeds) if speeds else 0
            if max_speed > 2.0 and avg_speed < 0.3:
                is_anomalous = True
                anomaly_type = "erratic_movement"
                score = 0.5
                description = f"异常运动模式: 突发高速 ({max_speed:.1f}m/s) 后静止"
            elif avg_speed > 1.5:
                is_anomalous = True
                anomaly_type = "high_speed"
                score = 0.4
                description = f"持续高速移动: 平均 {avg_speed:.1f}m/s"

        logger.info(f"DetectAnomaly: dog={request.dog_id} anomalous={is_anomalous} type={anomaly_type}")

        return pb2.AnomalyResponse(
            dog_id=request.dog_id,
            is_anomalous=is_anomalous,
            anomaly_type=anomaly_type,
            anomaly_score=score,
            description=description,
        )


def serve():
    port = 50051
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    pb2_grpc.add_ThreatAssessmentServicer_to_server(ThreatAssessmentServicer(), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info(f"AI server started on port {port}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
