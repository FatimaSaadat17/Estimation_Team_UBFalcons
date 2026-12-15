# One confirmed cone, in the map frame. PROVISIONAL until Platform freezes the shared interfaces.
uint32 id                      # stable, not consecutive; can disappear if two cones merge
geometry_msgs/Point position   # metres, z is always 0
string colour                  # blue, yellow, orange, big_orange or unknown
float64[4] covariance          # m^2, row by row: xx, xy, yx, yy
uint32 n_observations          # sightings fused into this cone
uint32 last_seen_step          # estimator step of the last sighting
