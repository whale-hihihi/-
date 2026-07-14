# Patrol task execution status
string task_id
string status            # DRAFT, SAVED, DEPLOYED, EXECUTING, COMPLETED, CANCELLED, ABORTED
int32 current_waypoint_index
int32 total_waypoints
float32 progress         # 0.0 - 1.0
string current_action    # PASS, SCAN, HOVER, OBSERVE
