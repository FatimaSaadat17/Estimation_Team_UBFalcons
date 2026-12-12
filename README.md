# UB Falcons Racing · Estimation & Mapping

Group 02 maintains vehicle pose estimation, cone mapping and the handoff to Planning. All results here are from synthetic replays.

## Weekly work

Each member branch starts from the same reviewed tree. Use the matching row on your branch. The weekly folders link to the working modules so that each program keeps one source path.

| Branch | Week 1 · Shared baseline | Week 2 · Design | Week 3 · Validation |
| --- | --- | --- | --- |
| fatima | [Cone checks](weeks/week-01/fatima/) | [Noise model](weeks/week-02/fatima/) | [Paired scores](weeks/week-03/fatima/) |
| fateen | [Frames](weeks/week-01/fateen/) | [EKF design](weeks/week-02/fateen/) | [Results and report](weeks/week-03/fateen/) |
| moazzam/team | [Motion](weeks/week-01/moazzam/) | [Association](weeks/week-02/moazzam/) | [Map comparison](weeks/week-03/moazzam/) |
| zayd | [Reference checks](weeks/week-01/zayd/) | [Map contract](weeks/week-02/zayd/) | [ROS 2 handoff](weeks/week-03/zayd/) |

Use **main** for integration. Open pull requests from the named branches into main. Keep new weekly notes and deliverables under `weeks/week-NN/member/`. The original `moazzam/task3-cone-association` branch retains the earlier mapper snapshot.

## Current evidence

- [Fatima’s scenario generator](task1_motion_validation/) and [Fateen’s paired comparison](task2/results/fatima/comparison/) cover 30 runs. Task 2 improved position RMSE on 29 runs and heading MAE on all 30 versus dead reckoning.
- [Fateen’s estimator](task2/) exports poses with covariance. [Moazzam’s mapper](task3_cone_association/) recovered 46 cones with zero duplicates on all three [track runs](task2/results/maps.csv).
- The original Task 1 and Task 3 notes describe the earlier Week 1 reference. The Task 2 exports are now available. [Zayd’s map sample](task2/results/two_laps/map.json) is ready for offline inspection. Live ROS 2 publishing and Planning reception remain unverified.

## Test from the repository root

Use Python 3.11 in a fresh virtual environment.

```sh
python -m pip install -r task2/requirements.txt
python -m pytest -q
```

The [test log](task2/results/tests.log) covers 102 tests. See the [replay instructions](task2/README.md) to regenerate synthetic outputs.
