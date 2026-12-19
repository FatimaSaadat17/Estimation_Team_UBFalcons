# Cone map contract: review and proposal

**Owner:** Zayd · **Status:** proposed by Estimation, not yet agreed with Planning or Platform

> **Update, 19 December:** the published message now follows Platform's official `falcons_msgs/ConeMap` (10 Hz, 0.4 s time-out, reliable, keep last 5, volatile). Where this page differs on message fields, rate or QoS, the official format wins. See the [Week 3 README](../../week-03/zayd/README.md#official-format-what-planning-receives). The rest (frame, units, id rules, subscriber rules) still applies.

This reviews Moazzam's [map hand-over proposal](../../../task3_cone_association/docs/map_interface.md) against the code and the exported maps. All evidence is from synthetic replays.

## Result

The frame, units and cone fields can be used as proposed. Two header fields need a fix in the exporter, and the rule about cones disappearing needs clearer wording. Planning and Platform still have to answer the questions at the end.

## What we checked

| Item | Finding | Action |
| --- | --- | --- |
| Frame and units | All five exported maps we checked use `map`, metres and m² | Keep |
| Cone fields | All five maps pass [check_map.py](check_map.py) | Keep |
| `seq` | Documented as an update counter, but the exporter writes the last pose **step**. In `dropout`, `seq` is 150 after only 145 scans | Fix in the exporter |
| `stamp` | Documented as the pose time of the last map update, but the exporter writes the time of the last **pose**. The two are equal in our samples. They differ if the final poses have no detections, and the map then looks fresher than it is | Fix in the exporter |
| Stable ids | Ids are not reused, but a published id **can disappear** when two published cones merge. This did not happen in the four Task 2 replays; a test reproduces it | State the rule below |
| Id gaps | Ids are not consecutive (`dropout` has 46 cones and a highest id of 50) | Never use an id as an array index |
| Position changes | A published cone moved by up to 0.28 m in one scan with base or dropout noise, and 0.55 m with high noise | Planning must accept small moves |
| Publishing delay | A cone needs 3 sightings. Typical delay after the first sighting was 2 steps (0.4 s), or 5 steps (1.0 s) with dropout. The longest was 21 steps (4.2 s) | Planning must allow for late cones |

The five maps are `base`, `dropout`, `high_noise` and `two_laps` from Task 2, and `map_track_base_ekf.json` from Task 3. The position and delay figures come from replaying the four Task 2 runs.

## Comparison with the Simulation group's draft

The Simulation group's [draft interfaces](https://github.com/Huai-cheng/Ubfalcons-AI/blob/main/docs/interfaces.md) (v0.1, 2 December) use the same topic, frame and units. They are also a proposal; Platform owns the final version.

| Item | Simulation draft | This proposal |
| --- | --- | --- |
| Topic | `/estimation/cone_map` | Same |
| Frame and units | `map`, metres, +X forward, +Y left | Same |
| Rate | 5 to 10 Hz | About 5 Hz |
| Timeout | 500 ms, then the map counts as missing | Same |
| `stamp` | Capture time | Pose time of the last scan applied |
| Message type | Not decided | Custom message with `id` |

The timeout makes the `stamp` fix more important: a map with a wrong time could be trusted when it should not be.

## Proposed contract

**Header**

| Field | Rule |
| --- | --- |
| `frame_id` | Always `map`: origin at the start pose, +X initial forward, +Y left |
| `stamp` | Seconds. Pose time of the last scan applied to the map |
| `seq` | Goes up by one for each scan applied |

**Each cone:** `id`, `x`, `y`, `colour`, `covariance`, `n_observations`, `last_seen_step`, as defined in the hand-over proposal.

**Rules for the subscriber**

1. Each message is the **full map**. Replace the previous map; do not add to it.
2. A cone missing from a new message is no longer in the map. Its id may have been merged into an older one.
3. Match cones between messages by `id`, never by their position in the list.
4. Use `stamp` to judge the age of the map, not the arrival time.
5. Only confirmed cones are sent. Having no cone in an area does not prove the area is clear.

## Proposed ROS 2 settings

| Setting | Proposal | Reason |
| --- | --- | --- |
| Topic | `/estimation/cone_map` | Suggested in the hand-over and in Simulation's draft |
| Rate | Once per applied scan, about 5 Hz | The sample maps are about 7 kB as JSON, so throttling is not needed for size |
| Reliability | Reliable | Each message is the whole map |
| History | Keep last, depth 1 | Only the newest map matters |
| Durability | Transient local | A subscriber that starts late can receive the latest map. It must also request transient local |
| Tentative cones | Not on this topic | Planning should not act on unconfirmed cones. A separate debug topic can be added later |

**Message type:** we recommend a custom message that carries `id`. `eufs_msgs/ConeArrayWithCovariance` covers position, colour and covariance, but has no place for `id`, `n_observations` or `last_seen_step`. If Planning does not need those three fields, the existing eufs message is simpler.

## Questions to close

| # | Question | Who | Our proposal | Answer |
| --- | --- | --- | --- | --- |
| 1 | Do you need stable ids, sighting counts or last-seen steps? | Planning | Yes, custom message | *Open* |
| 2 | Is about 5 Hz, full map each time, acceptable? | Planning | Yes | *Open* |
| 3 | Can you handle cones moving slightly, merging and appearing late? | Planning | Required | *Open* |
| 4 | How old can a map be before you stop using it? | Planning | 0.5 s, from Simulation's draft | *Open* |
| 5 | Are the topic name and QoS settings acceptable? | Platform | As above | *Open* |
| 6 | Which package will hold the message, and which clock sets `stamp`? | Platform | `cone_map_msgs` from [Week 3](../../week-03/zayd/) until the shared package exists; ROS time | *Open* |
| 7 | Can `stamp` and `seq` be changed in `map_from_csv.py`? | Moazzam | Use the last applied scan and a scan count | *Open* |

Once questions 1 to 6 are answered and the exporter is fixed, change the status at the top to **agreed** and use this contract for the Week 3 ROS 2 handoff.
