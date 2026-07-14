# TrackingCommand.msg — ESKF 3D 目标跟踪输出 (Phase 3)
# 由 go2_eskf 发布，被 go2_follow / multimodal_fusion_node 消费
std_msgs/Header header
float64[3] position       # [x, y, z] 在 odom 系下的目标 3D 位置
float64[3] velocity       # [vx, vy, vz] 目标 3D 速度
float64[36] covariance    # 6×6 位置+速度协方差矩阵 (row-major)
float64 distance           # 水平距离 (m)
float64 azimuth            # 相对方位角 (rad, +右/−左, 0=正前方)
bool is_tracking           # ESKF 是否已建立稳定锁定
string track_id            # 关联的跟踪 ID
