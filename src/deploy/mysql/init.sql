-- GO2 自主巡逻系统 MySQL Schema
-- 版本: V1.0
-- 日期: 2026-04-22

SET NAMES utf8mb4;
SET CHARACTER SET utf8mb4;

-- ── 用户表 ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS `user` (
    `id`              VARCHAR(36)  PRIMARY KEY,
    `username`        VARCHAR(100) NOT NULL UNIQUE,
    `password_hash`   VARCHAR(255) NOT NULL,
    `display_name`    VARCHAR(200),
    `role`            ENUM('ADMIN','COMMANDER','OPERATOR') NOT NULL DEFAULT 'OPERATOR',
    `is_active`       BOOLEAN DEFAULT TRUE,
    `created_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `last_login_at`   DATETIME NULL,
    INDEX `idx_role` (`role`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 机器狗表 ────────────────────────────────────────
CREATE TABLE IF NOT EXISTS `dog` (
    `id`              VARCHAR(36)  PRIMARY KEY,
    `name`            VARCHAR(100) NOT NULL UNIQUE,
    `serial_number`   VARCHAR(100) UNIQUE,
    `model`           VARCHAR(50)  DEFAULT 'GO2',
    `ip_address`      VARCHAR(45),
    `status`          ENUM('ONLINE','OFFLINE','MAINTENANCE','EMERGENCY') DEFAULT 'OFFLINE',
    `last_heartbeat`  DATETIME NULL,
    `created_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX `idx_status` (`status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 巡逻任务表 ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS `patrol_task` (
    `task_id`         VARCHAR(36)  PRIMARY KEY,
    `task_name`       VARCHAR(200) NOT NULL,
    `description`     TEXT,
    `status`          ENUM('DRAFT','SAVED','DEPLOYED','EXECUTING','COMPLETED','CANCELLED','ABORTED')
                      NOT NULL DEFAULT 'DRAFT',
    `assigned_dog_id` VARCHAR(36),
    `created_by`      VARCHAR(36)  NOT NULL,
    `created_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `updated_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    `started_at`      DATETIME NULL,
    `completed_at`    DATETIME NULL,
    `schedule_type`   ENUM('ONCE','PERIODIC','CRON') NOT NULL DEFAULT 'ONCE',
    `schedule_config` JSON,
    `progress`        FLOAT DEFAULT 0.0,
    FOREIGN KEY (`assigned_dog_id`) REFERENCES `dog`(`id`),
    FOREIGN KEY (`created_by`)      REFERENCES `user`(`id`),
    INDEX `idx_status`  (`status`),
    INDEX `idx_dog`     (`assigned_dog_id`),
    INDEX `idx_created` (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 航点表 ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS `waypoint` (
    `waypoint_id`     VARCHAR(36)  PRIMARY KEY,
    `task_id`         VARCHAR(36)  NOT NULL,
    `sequence_order`  INT NOT NULL,
    `latitude`        DECIMAL(10,7) NOT NULL,
    `longitude`       DECIMAL(10,7) NOT NULL,
    `altitude`        DECIMAL(8,2) DEFAULT 0,
    `action_type`     ENUM('PASS','SCAN','HOVER','OBSERVE') NOT NULL DEFAULT 'PASS',
    `dwell_time_sec`  INT DEFAULT 0,
    `heading_deg`     DECIMAL(5,2) NULL,
    FOREIGN KEY (`task_id`) REFERENCES `patrol_task`(`task_id`) ON DELETE CASCADE,
    INDEX `idx_task_order` (`task_id`, `sequence_order`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 威胁存档表 ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS `threat_archive` (
    `threat_id`       VARCHAR(36)  PRIMARY KEY,
    `threat_type`     VARCHAR(100) NOT NULL,
    `threat_level`    ENUM('LOW','MEDIUM','HIGH','CRITICAL') NOT NULL,
    `status`          ENUM('PENDING','CONFIRMED','DISMISSED','TRACKING','ESCALATED','RESOLVED')
                      NOT NULL DEFAULT 'PENDING',
    `detected_by_dog` VARCHAR(36)  NOT NULL,
    `detected_at`     DATETIME NOT NULL,
    `latitude`        DECIMAL(10,7),
    `longitude`       DECIMAL(10,7),
    `altitude`        DECIMAL(8,2) DEFAULT 0,
    `confidence`      FLOAT NOT NULL,
    `class_label`     VARCHAR(100),
    `description`     TEXT,
    `image_url`       VARCHAR(500),
    `resolved_at`     DATETIME NULL,
    `resolved_by`     VARCHAR(36) NULL,
    `notes`           TEXT,
    FOREIGN KEY (`detected_by_dog`) REFERENCES `dog`(`id`),
    FOREIGN KEY (`resolved_by`)     REFERENCES `user`(`id`),
    INDEX `idx_level`       (`threat_level`),
    INDEX `idx_status`      (`status`),
    INDEX `idx_detected_at` (`detected_at`),
    INDEX `idx_dog`         (`detected_by_dog`),
    INDEX `idx_type_level`  (`threat_type`, `threat_level`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 威胁警报表 ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS `threat_alert` (
    `alert_id`        VARCHAR(36)  PRIMARY KEY,
    `threat_id`       VARCHAR(36),
    `dog_id`          VARCHAR(36) NULL,
    `alert_level`     ENUM('LOW','MEDIUM','HIGH','CRITICAL') NOT NULL,
    `status`          ENUM('INITIAL','PENDING','CONFIRMED','DISMISSED','TRACKING','ESCALATED','RESOLVED')
                      NOT NULL DEFAULT 'INITIAL',
    `message`         TEXT NOT NULL,
    `created_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `acknowledged_at` DATETIME NULL,
    `acknowledged_by` VARCHAR(36) NULL,
    `resolved_at`     DATETIME NULL,
    FOREIGN KEY (`threat_id`)       REFERENCES `threat_archive`(`threat_id`),
    FOREIGN KEY (`acknowledged_by`) REFERENCES `user`(`id`),
    INDEX `idx_status`  (`status`),
    INDEX `idx_level`   (`alert_level`),
    INDEX `idx_created` (`created_at`),
    INDEX `idx_dog`     (`dog_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 威胁标记表 ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS `threat_mark` (
    `mark_id`         VARCHAR(36)  PRIMARY KEY,
    `threat_id`       VARCHAR(36),
    `mark_type`       ENUM('KEEP_OUT','CAUTION','POINT_OF_INTEREST','INCIDENT') NOT NULL,
    `priority`        INT DEFAULT 0,
    `latitude`        DECIMAL(10,7) NOT NULL,
    `longitude`       DECIMAL(10,7) NOT NULL,
    `radius_meters`   DECIMAL(8,2) DEFAULT 10.0,
    `created_by`      VARCHAR(36)  NOT NULL,
    `created_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `expires_at`      DATETIME NULL,
    `notes`           TEXT,
    FOREIGN KEY (`threat_id`)  REFERENCES `threat_archive`(`threat_id`),
    FOREIGN KEY (`created_by`) REFERENCES `user`(`id`),
    INDEX `idx_type`     (`mark_type`),
    INDEX `idx_location` (`latitude`, `longitude`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 威胁规则表 ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS `threat_rules` (
    `rule_id`         VARCHAR(36)  PRIMARY KEY,
    `rule_name`       VARCHAR(200) NOT NULL,
    `rule_type`       VARCHAR(50)  NOT NULL,
    `rule_condition`  JSON NOT NULL,
    `rule_action`     JSON NOT NULL,
    `priority`        INT DEFAULT 0,
    `is_active`       BOOLEAN DEFAULT TRUE,
    `created_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `updated_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX `idx_type_active` (`rule_type`, `is_active`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 系统参数表 ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS `system_parameter` (
    `param_key`       VARCHAR(200) PRIMARY KEY,
    `param_value`     JSON NOT NULL,
    `param_section`   VARCHAR(100) NOT NULL,
    `description`     TEXT,
    `updated_by`      VARCHAR(36),
    `updated_at`      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX `idx_section` (`param_section`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 警报事件表（事件溯源） ──────────────────────────
CREATE TABLE IF NOT EXISTS `alert_event` (
    `event_id`        VARCHAR(36)  PRIMARY KEY,
    `alert_id`        VARCHAR(36)  NOT NULL,
    `event_type`      ENUM('CREATED','ACKNOWLEDGED','DISMISSED','CONFIRMED','TRACKING','ESCALATED','RESOLVED')
                      NOT NULL,
    `performed_by`    VARCHAR(36),
    `performed_at`    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `details`         JSON,
    FOREIGN KEY (`alert_id`) REFERENCES `threat_alert`(`alert_id`),
    INDEX `idx_alert` (`alert_id`),
    INDEX `idx_time`  (`performed_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ── 初始数据 ────────────────────────────────────────
INSERT IGNORE INTO `user` (`id`, `username`, `password_hash`, `display_name`, `role`) VALUES
('sys-admin-00000000-0000-0000-0000-000000000001', 'admin', '$2b$12$ofFkuqq81EJ8gwBLW5SjKuUL4SfL9wmdewN9G7ZvG2XOYu/XfCZGu', '系统管理员', 'ADMIN');

INSERT IGNORE INTO `dog` (`id`, `name`, `serial_number`, `model`, `ip_address`, `status`) VALUES
('dog-00000000-0000-0000-0000-000000000001', 'GO2-Alpha', 'GO2-EDU-001', 'GO2-EDU', '192.168.123.161', 'OFFLINE');

INSERT IGNORE INTO `system_parameter` (`param_key`, `param_value`, `param_section`, `description`) VALUES
('yolo.confidence_threshold', '0.5', 'perception', 'YOLO 检测置信度阈值'),
('yolo.model_name', '"yolov8n"', 'perception', 'YOLO 模型文件名'),
('patrol.default_speed_level', '3', 'patrol', '默认速度等级 (1-5)'),
('patrol.default_gait', '"trot"', 'patrol', '默认步态模式'),
('patrol.position_tolerance_m', '0.5', 'patrol', '航点到达判定距离 (米)'),
('patrol.heading_tolerance_deg', '15.0', 'patrol', '航点到达判定角度 (度)'),
('alert.auto_acknowledge_timeout_sec', '300', 'alert', '警报自动确认超时 (秒)'),
('comm.heartbeat_interval_sec', '5', 'communication', '心跳间隔 (秒)'),
('comm.reconnect_max_retries', '10', 'communication', '最大重连次数'),
('comm.telemetry_rate_hz', '1.0', 'communication', '遥测上报频率 (Hz)');
