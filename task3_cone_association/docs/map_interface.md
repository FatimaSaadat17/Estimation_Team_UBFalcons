# Map hand-over: Task 3 (Moazzam) → Task 4 (Zayd)

**Status:** proposal from the mapping side, to agree with Zayd, Platform and Planning.
Everything below is what the mapper produces today; names can change if the team agrees on something else.

## What the map contains
One entry per **published** cone. Tentative cones, seen fewer than 3 times, are never published.

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `id` | int | – | Stable id for the cone. It never changes while the cone exists. When two entries are merged, the **older id is kept**. |
| `x`, `y` | float | m | Position in the `map` frame |
| `colour` | string | – | `blue`, `yellow`, `orange`, `big_orange` or `unknown` (Perception's labels) |
| `covariance` | 4 floats | m² | 2×2 position covariance, row-major `[xx, xy, yx, yy]`. Floored at 0.1 m standard deviation (0.01 m²). |
| `n_observations` | int | – | How many sightings were fused into this cone |
| `last_seen_step` | int | – | Estimator step when the cone was last seen |

Header: `frame_id` (`"map"`), `stamp` (s, the pose time of the last scan applied to the map), `seq` (number of scans applied). `map_from_csv.py` writes both this way since 19 Dec (before that it wrote the last pose's time and step).

## Frames and units (unchanged from Week 1)
- **`map`**: fixed to the track. Origin = car pose at the start, +X = the car's initial forward direction, +Y = left, z up. Angles are counter-clockwise positive, in radians.
- Units are metres, radians and seconds.
- Cone detections come in **`base_link`** (car frame: +X forward, +Y left) as range and bearing.

## Update behaviour
- The map is updated once per scan (each Perception frame that has a pose).
- Every update publishes the **full map** (all published cones), not just changes. That keeps the subscriber simple, and the map stays small (~50–150 cones).
- Cones are **not deleted** when they are temporarily not seen (missed detections). Only tentative, unpublished cones can be dropped.
- Cone positions keep improving slightly as more sightings arrive; ids stay the same.

## Example files
- `results/map_track_base_ekf.json` (46 cones, base noise, estimated pose)
- `results/map_track_high_noise_ekf.json` (high-noise run)
- Same data as CSV: `results/map_track_*_ekf.csv`

```json
{
  "header": {"frame_id": "map", "stamp": 30.0, "seq": 150,
             "units": {"position": "m", "covariance": "m^2"}},
  "cones": [
    {"id": 0, "x": 3.2499, "y": 2.2834, "colour": "blue",
     "covariance": [0.01, 0.0, 0.0, 0.01], "n_observations": 30, "last_seen_step": 150}
  ]
}
```

## Suggested ROS 2 mapping (Zayd to decide)
A message used by many Formula Student teams is `eufs_msgs/ConeArrayWithCovariance`. It has a header plus one array per colour (`blue_cones`, `yellow_cones`, `orange_cones`, `big_orange_cones`, `unknown_color_cones`). Each element holds a `geometry_msgs/Point` and a 4-element covariance, which matches the fields above one-to-one. It has **no id field**, though. If Planning needs stable ids, either use a custom message (`ConeWithId[]`), or publish ids in a parallel array.

- Topic suggestion: `/estimation/cone_map`, QoS reliable, depth 1 (latest map is all that matters)
- Frame: `map`; timestamp = pose time of the last update

## Questions still open
1. Does Planning want ids? If not, the eufs message works as-is.
2. Update rate: every scan (~5 Hz in our simulation), or throttled?
3. Do we also publish tentative cones (e.g. on a separate debug topic)?
