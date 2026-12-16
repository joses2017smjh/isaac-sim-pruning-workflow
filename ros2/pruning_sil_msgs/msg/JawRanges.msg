# One ranged reading of a beam grid across the jaw gap: a sensor the mock pruner does
# not have yet (isaaclab_pruning.sensors.jaw_beam_grid). Each beam reports how far from
# each jaw face its first obstruction is, so the gate can ask for one centred spur of
# the claimed thickness and nothing else between the jaws
# (isaaclab_pruning.task.jaw_reading). JawPresence carries only blocked flags.

# stamp: the control cycle (sensor bundle) this reading belongs to.
# frame_id: the tool frame the grid is fixed in.
std_msgs/Header header

# Beams in the grid. near_m and far_m must each have exactly this many entries, in the
# same beam order as JawPresence.blocked.
uint8 beams
# Distance between the two jaw faces along the closing axis, metres.
float64 gap_m
# Per beam: distance from the first jaw face to the first obstruction, metres; negative
# when that side sees none.
float64[] near_m
# Per beam: the same from the second jaw face.
float64[] far_m
