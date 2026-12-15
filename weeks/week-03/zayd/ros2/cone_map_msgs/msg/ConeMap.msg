# The full cone map. Each message replaces the previous one.
# PROVISIONAL until Platform freezes the shared interfaces.
std_msgs/Header header   # frame_id "map"; stamp = pose time of the last scan applied
uint32 seq               # goes up by one for each scan applied
Cone[] cones
