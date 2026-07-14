# Dog hardware health status
std_msgs/Header header
string dog_id
float32 battery_percent
float32 battery_voltage
string gait_mode          # StaticWalk, TrotRun, EconomicGait
int32 speed_level         # 1-5
float32 cpu_temp_c
float32 gpu_temp_c
bool obstacle_avoidance_enabled
bool emergency_stop
