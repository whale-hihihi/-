# Single LiDAR target 3D position with computed spatial attributes.
# Published by go2_target_tracker, consumed by multimodal_fusion_node.

float64 x                # 聚类中心 X (odom 帧, 米)
float64 y                # 聚类中心 Y
float64 z                # 聚类中心 Z
float64 distance         # 水平距离 (米), sqrt(x²+y²) from robot
float64 azimuth          # 相对机器人朝向的方位角 (弧度), 正=右, 负=左, 0=正前方
float64 size             # 聚类包围盒最大边长 (米)
int32 n_points           # 聚类点数
bool in_forward_fov      # 是否在机器人前向 FOV 内
