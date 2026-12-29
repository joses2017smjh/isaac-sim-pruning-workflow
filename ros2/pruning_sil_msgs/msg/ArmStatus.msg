# What the arm's own side is doing, sent in every control update by ros2/pruning_arm_control.

# stamp: the time of the control update. frame_id: frame of both poses.
std_msgs/Header header
# Control updates since the controller was started.
uint64 update

# WAITING: no command obeyed since the start; the arm is told to stay where it was.
# FOLLOWING: the gate's newest command is passed on.
# HELD: the arm is told to stay where it was when the hold began, until the controller is started again.
uint8 WAITING=0
uint8 FOLLOWING=1
uint8 HELD=2
uint8 state

uint8 NONE=0
uint8 NO_COMMAND=1
uint8 UNUSABLE_COMMAND=2
uint8 COMMAND_BACK_IN_TIME=3
uint8 UNUSABLE_ARM=4
# Only with the parameter stop_at_the_arm, which is on by default.
uint8 STOP_ASKED=5
uint8 reason

# Control updates since the last command was obeyed.
uint32 updates_since_command
# The update in which the hold began, 0 while there is none.
uint64 held_at_update
# The stamp of the last command obeyed, 0 before the first.
builtin_interfaces/Time command_stamp

geometry_msgs/Pose measured
geometry_msgs/Pose commanded
float64 jaw_measured
float64 jaw_commanded
