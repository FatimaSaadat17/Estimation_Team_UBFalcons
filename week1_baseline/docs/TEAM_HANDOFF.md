# Demonstration and team handoff

## Five-minute technical walkthrough

**00:00–00:40 — frames:** Show `results/01_coordinate_frames.png`: car +X is forward, car +Y left, yaw CCW; explain `p_world = R(yaw) p_car + car_xy`. Note agreement needed with Perception.

**00:40–01:30 — odometry:** Show `results/02_trajectory_comparison.png`: integrate measured speed and yaw rate; red dashed trajectory drifts, despite correct motion equations, because measurements have bias and noise. The synthetic truth is a scoring reference only.

**01:30–02:20 — mapping:** Show `results/04_five_cone_mapping.png`: same five cones observed four times without duplicates. Show `results/05_association_failure_case.png`: nearby blue/yellow cones will merge in a pure nearest-distance map unless color is respected.

**02:20–03:00 — error:** Show `results/03_position_and_heading_errors.png`, with position error in metres and heading error in degrees. Explain RMSE measures overall displacement accuracy over time.

**03:00–04:15 — EKF-SLAM:** Predict vehicle movement, match repeated range/bearing detections, correct state with innovation, add new landmarks and update joint uncertainty. The initial simulated RMSE is 0.152 m vs 2.796 m for dead reckoning. This is NOT real car or FSDS validation.

**04:15–05:00 — failure cases and action:** Show `results/06_noise_and_dropout_comparison.png`. Under high noise the mapper becomes 110 entries for 46 cones: bad association. To progress, request an actual simulator log and calibrate the filter to the measured uncertainty; show the executed OpenCV known-map reference benchmark (0.194 m RMSE); optionally install FilterPy for an additional filter-level comparison.

## Task ownership proposal (adjust together)

- **Fateen:** Integrate scripts, document frame conventions, produce demonstrations and test acceptance.
- **Moazzam:** Validate and tune motion integration and sensor-time alignment; build realistic noise/replay tests.
- **Fatima:** Test cone associations, map uniqueness, colour error cases and precision/recall of landmarks.
- **Zayd:** Stress-test EKF-SLAM, reproduce metrics, review executed OpenCV benchmark and run optional FilterPy benchmark, document failures.

These are proposed assignments, **not** statements about actual team member contributions.

## Acceptance and review

- [x] 90-degree rotation and transform round-trip unit tests
- [x] stationary/straight/constant-turn motion unit tests
- [x] plot truth vs predicted vehicle route from noisy controls
- [x] five cones remain five after four observation scans
- [x] show distance-only matching can fail
- [x] position error and heading error versus time
- [x] from-scratch joint-state EKF-SLAM with mapping
- [x] seed-fixed baseline, high-noise, and dropped detections
- [x] unit tests demonstrate ground truth not used in the estimator
- [x] execute an independently maintained open-source OpenCV 2D localisation algorithm on the same synthetic observations (pre-mapped cone reference)
- [ ] execute optional open-source FilterPy EKF benchmark (dependency unavailable during build)
- [ ] replay actual simulator log (none provided)
- [ ] compare to production-grade external SLAM package on the *same* unknown-map problem
