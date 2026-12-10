#!/usr/bin/env python3
"""Create a professional standalone multi-page task submission PDF with actual figures."""
from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT,TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate,Paragraph,Spacer,Image,Table,
                                TableStyle,PageBreak,KeepTogether)
from PIL import Image as PILImage
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
OUT=ROOT/'docs'/'UBFalcons_Group02_Week1_Report.pdf'
J=json.loads((RES/'summary_metrics.json').read_text())
W,H=A4
BLACK=colors.HexColor('#171c26');GREY=colors.HexColor('#555b64')
RED=colors.HexColor('#df1126');BLUE=colors.HexColor('#1579ad')
LIGHT=colors.HexColor('#eef3f8');PALE=colors.HexColor('#f8f9fb')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='EyebrowUB',fontName='Helvetica-Bold',fontSize=9.1,leading=14,textColor=BLUE,spaceAfter=5))
styles.add(ParagraphStyle(name='TitleUB',fontName='Helvetica-Bold',fontSize=25.5,leading=30,textColor=BLACK,spaceAfter=7))
styles.add(ParagraphStyle(name='SectionUB',fontName='Helvetica-Bold',fontSize=15.5,leading=20,textColor=BLACK,spaceBefore=6,spaceAfter=9))
styles.add(ParagraphStyle(name='SubUB',fontName='Helvetica-Bold',fontSize=11.8,leading=16,textColor=BLACK,spaceBefore=9,spaceAfter=5))
styles.add(ParagraphStyle(name='BodyUB',fontName='Helvetica',fontSize=9.6,leading=14.5,textColor=BLACK,spaceAfter=8))
styles.add(ParagraphStyle(name='SmallUB',fontName='Helvetica',fontSize=8.5,leading=12.4,textColor=GREY,spaceAfter=6))
styles.add(ParagraphStyle(name='LabelUB',fontName='Helvetica-Bold',fontSize=8.2,leading=11,textColor=GREY,spaceAfter=4))
styles.add(ParagraphStyle(name='StatUB',fontName='Helvetica-Bold',fontSize=16.5,leading=21,textColor=BLACK))
styles.add(ParagraphStyle(name='TableUB',fontName='Helvetica',fontSize=8.7,leading=12.2,textColor=BLACK))
styles.add(ParagraphStyle(name='CodeUB',fontName='Courier',fontSize=9.1,leading=13,textColor=BLACK,backColor=LIGHT,borderPadding=(8,8,8,8),spaceAfter=10))
P=lambda t,style='BodyUB':Paragraph(t,styles[style])

def figure(filename,maxw=510,maxh=285):
    path=RES/filename
    with PILImage.open(path) as im:
        w,h=im.size
    k=min(maxw/w,maxh/h)
    return Image(str(path),width=w*k,height=h*k)

def section(title,slug):
    return [P(slug,'EyebrowUB'),P(title,'SectionUB')]

def make_table(rows,widths=None,heading=True):
    cells=[[P(str(v),'TableUB') for v in row] for row in rows]
    tab=Table(cells,colWidths=widths,hAlign='LEFT',repeatRows=1 if heading else 0)
    rules=[('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),
      ('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8),
      ('LINEBELOW',(0,-1),(-1,-1),.6,colors.HexColor('#d8dde1'))]
    if heading:rules.extend([('BACKGROUND',(0,0),(-1,0),LIGHT),('TEXTCOLOR',(0,0),(-1,0),BLACK)])
    for i in range(1 if heading else 0,len(rows)):
        if i%2==0:rules.append(('BACKGROUND',(0,i),(-1,i),PALE))
    tab.setStyle(TableStyle(rules))
    return tab

def page(canvas,doc):
    canvas.saveState()
    canvas.setStrokeColor(RED);canvas.setLineWidth(3)
    canvas.line(39,H-37,W-39,H-37)
    canvas.setFont('Helvetica-Bold',8.3);canvas.setFillColor(GREY)
    canvas.drawString(40,22,'UBFALCONS RACING  /  AI & AUTONOMY  /  GROUP 02')
    canvas.setFont('Helvetica',8.3)
    canvas.drawRightString(W-40,22,f'WEEK 1  •  {doc.page:02}')
    canvas.restoreState()

def build():
    doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=40,leftMargin=40,topMargin=59,bottomMargin=42,
                          title='UB Falcons Group 02: Estimation and Mapping | Week 1',
                          author='UB Falcons Racing — Group 02')
    b=J['base'];story=[]
    story += [P('UBFALCONS RACING   /   GROUP 02','EyebrowUB'),
              P('ESTIMATION<br/>AND MAPPING','TitleUB'),
              P('Fateen  ·  Moazzam  ·  Fatima  ·  Zayd','BodyUB'),
              P('Week 1 implementation report — Tasks 1 to 4 + open challenge','SmallUB'),
              Spacer(1,6),
              make_table([['BASELINE / SIMULATED','DEAD RECKONING','EKF-SLAM'],
                ['Position RMSE',f"{b['dead_reckoning']['position_rmse_m']:.3f} m",f"{b['ekf_slam']['position_rmse_m']:.3f} m"],
                ['Cones in 5-cone demo','Expected: 5','Actual: 5, four scans'],
                ['Synthetic loop cones','46 true',f"{b['ekf_slam_map']['mapped_cones']} mapped"]],[199,154,162]),
              Spacer(1,14),figure('02_trajectory_comparison.png',510,282),
              P('Figure 1. Measured-control dead reckoning (red dashed) drifts from the simulator truth; unknown-map EKF-SLAM (blue) recovers the trajectory on this fixed synthetic seed. The green known-map benchmark has access to an oracle map and is a separate, easier scenario.','SmallUB'),
              P('<b>Evidence boundary:</b> This report is based on a synthetic recording generated in Python. No live car measurement or Formula Student simulator log was supplied. An OpenCV known-map reference was executed; the optional FilterPy comparison was not.','SmallUB')]
    story.append(PageBreak())
    story += section('TASK 1  /  Specify coordinate frames','COORDINATE SYSTEMS')
    story += [P('World is a planar right-handed X/Y frame measured in metres. Vehicle +X is forward and +Y is left. Positive heading (yaw) rotates counter-clockwise, measured in radians. A sensor mount has a configurable translation and yaw relative to the car. The real optical camera convention must be adapted through the sensor transform before use.'),
              P('p_world = R(yaw) · p_car + car_position<br/>p_car = R(yaw)<super>T</super> · (p_world - car_position)','CodeUB'),
              figure('01_coordinate_frames.png',500,258),
              P('Figure 2. A cone at (4, 1) m in the vehicle frame is rotated and translated into the world frame.','SmallUB'),
              P('<b>Verified examples:</b> move a reference origin 10 m forward and observe a point 3 m ahead: world X = 13 m. Turn the car through 90°: a point 3 m ahead becomes (0, 3) m. Sensor and world transforms pass numerical round-trip tests.'),
              P('<b>Team decision:</b> use this convention in every interface, including Perception; convert any simulator or optical camera coordinates explicitly, never silently.','SmallUB')]
    story.append(PageBreak())
    story += section('TASK 2  /  Integrate movement','ODOMETRY & VEHICLE POSE')
    story += [P('Measured forward speed v, measured turn rate ω, and timestep Δt are integrated using an exact constant-turn-rate arc; the estimator never substitutes simulator truth for measured speed or heading.'),
              P('Δx_body = v sin(ωΔt) / ω<br/>Δy_body = v [1 - cos(ωΔt)] / ω<br/>yaw_next = wrap(yaw + ωΔt)','CodeUB'),
              P('When ω approaches zero, the formula uses the stable straight-line limit Δx = vΔt and Δy = 0. When speed is zero, the car does not translate. The implementation updates yaw even while stationary if a rotation rate is measured.'),
              make_table([['Case','Expected movement','Test result'],
                          ['Stationary','No translation','Passed'],
                          ['Straight: 2 m/s, 1 s','2 metres forward','Passed'],
                          ['Constant quarter turn','Circular arc, 90° yaw','Passed'],
                          ['Full circular turn','Return to starting point','Passed']],[158,188,169]),
              Spacer(1,12),figure('02_trajectory_comparison.png',505,263),
              P('Figure 3. The red dead-reckoning estimate drifts because noisy measured velocity and yaw rate are integrated over time.','SmallUB')]
    story.append(PageBreak())
    story += section('TASK 3  /  Build a cone map','REPEATED LANDMARK MATCHING')
    story += [P('A new measured cone is projected into world coordinates using the current vehicle pose. A color-aware nearest-neighbour gate decides whether the observation updates an existing entry or creates a new entry; each stored cone can match at most one observation per scan.'),
              figure('04_five_cone_mapping.png',505,253),
              P('Figure 4. Five physical cones are observed from four vehicle positions. Each scan maintains exactly five map entities; estimated positions overlay true cones.','SmallUB'),
              figure('05_association_failure_case.png',435,172),
              P('Figure 5. Two real cones 0.16 m apart and with different colours become a single map entry under distance-only matching when observed in separate scans, but remain separate with colour-aware matching.','SmallUB'),
              P('<b>Full-track limitation:</b> the simpler odometry-based mapper produced 78 entries for 46 physical cones on the baseline because pose drift eventually placed repeated observations outside the matching radius. Joint EKF-SLAM removes those duplicates in the baseline but still fails under harsher noise.','SmallUB')]
    story.append(PageBreak())
    story += section('TASK 4  /  Measure estimation errors','ERROR ACCOUNTING')
    story += [P('Simulator truth is used only for offline comparison, never in prediction, filtering, or cone identity matching. Position error is the Euclidean separation between predicted and true X/Y; heading error is the absolute shortest yaw difference.'),
              P('e_position(t) = √[(x_est - x_true)² + (y_est - y_true)²]<br/>e_heading(t) = |wrap(yaw_est - yaw_true)|<br/>RMSE = √[mean(e_position(t)²)]','CodeUB'),
              figure('03_position_and_heading_errors.png',510,365),
              P('Figure 6. Position error and heading error plotted across the 30-second synthetic experiment. EKF-SLAM reduces both relative to dead reckoning on the default dataset.','SmallUB'),
              make_table([['Baseline metric','Dead reckoning','EKF-SLAM'],
                   ['Position RMSE',f"{b['dead_reckoning']['position_rmse_m']:.3f} m",f"{b['ekf_slam']['position_rmse_m']:.3f} m"],
                   ['Maximum position error',f"{b['dead_reckoning']['position_max_m']:.3f} m",f"{b['ekf_slam']['position_max_m']:.3f} m"],
                   ['Mean heading error',f"{b['dead_reckoning']['heading_mae_deg']:.2f}°",f"{b['ekf_slam']['heading_mae_deg']:.2f}°"]],[195,157,163])]
    story.append(PageBreak())
    story += section('OPEN CHALLENGE  /  From-scratch EKF-SLAM','ADVANCED ESTIMATION')
    story += [P('State: vehicle (X, Y, yaw) plus the 2D position of every discovered cone. The filter predicts the entire pose+landmark covariance, matches colour-compatible observations using innovation/Mahalanobis gating, creates landmarks with correlated uncertainty, then corrects the joint state with Joseph-form covariance updates.'),
              P('Raw inputs are synthetic noisy vehicle-speed/yaw-rate and cone range/bearing/color measurements. <b>Actual simulator ground-truth landmarks and observation IDs are never passed to EKF-SLAM.</b>'),
              figure('06_noise_and_dropout_comparison.png',505,247),
              P('Figure 7. EKF-SLAM remains more accurate than dead reckoning for the tested seeds, but worse sensor quality meaningfully increases its error.','SmallUB'),
              make_table([['Scenario','Dead reckoning RMSE','EKF-SLAM RMSE','SLAM / truth cones'],
                 ['Baseline','2.796 m','0.152 m','46 / 46'],
                 ['Higher noise','5.955 m','0.747 m','110 / 46'],
                 ['Fewer detections','3.031 m','0.598 m','46 / 46']],[117,140,131,127]),
              Spacer(1,12),
              P('<b>Observed failure:</b> under higher noise the map creates 110 estimates for 46 cones. The association gate is too permissive under some conditions and too inconsistent under others. This requires uncertainty-aware matching, outlier rejection, multi-hypothesis matching or a more robust SLAM backend; it must not be presented as solved.','SmallUB'),
              P('<b>Executed external reference:</b> OpenCV RANSAC geometric pose localization achieved 0.194 m RMSE using the known simulator cone map. It is an externally maintained 2D localisation algorithm, not an equivalent full SLAM run.','SmallUB')]
    story.append(PageBreak())
    story += section('Handoff, validation and next steps','INTEGRATION & ACCEPTANCE')
    story += [P('<b>Implemented:</b> frame conversion, vehicle kinematics, five-cone data association with counterexample, error plots, from-scratch EKF-SLAM, controlled synthetic-noise/dropout cases, and a recorded-data CSV interface. Automated testing returned <b>15 passed, 1 optional dependency skipped</b>.'),
              P('<b>Executed open-source comparison:</b> OpenCV `estimateAffinePartial2D` (RANSAC) geometrically localizes the car against a pre-existing truth cone map; it achieved <b>0.194 m RMSE</b> across the synthetic run (150 accepted corrections). This uses an independently maintained computer-vision algorithm, not a full SLAM package, and the known-map scenario is easier than unknown-map EKF-SLAM. `scripts/compare_opencv_localization.py` reproduces it.'),
              P('<b>Additional optional comparison:</b> `scripts/compare_filterpy.py` supplies the open-source FilterPy EKF backend for a known-map EKF comparison. FilterPy could not be installed in this environment and was not executed.'),
              P('<b>Recorded simulator data:</b> export control samples with columns `step,v_mps,yaw_rate_rps,dt_s`, and cone measurements with `step,range_m,bearing_rad,color`. Then run `python scripts/run_csv.py --odom [file] --observations [file]` and optionally provide a `--truth [file]` for evaluation only. Bearing must be measured from the vehicle frame after sensor-mount transformation.'),
              P('<b>Formula Student Driverless Simulator (FSDS):</b> its ROS bridge documents `/fsds/testing_only/odom` and `/fsds/testing_only/track` as ground-truth-only scoring sources, and `/tf_static` for vehicle-to-sensor mounts. Real inputs require cone detection from camera/LiDAR and speed/yaw-rate measurements; the delivered CSV tool does not run raw camera perception.'),
              make_table([['Completed','Still required before integration'],
                 ['Coordinate-frame and motion tests','Confirm real vehicle mount/frame definitions'],
                 ['Synthetic 5-cone mapping demo','Replay actual simulator detections'],
                 ['Route, heading and error plots','Tune association gate on measured logs'],
                 ['Executed OpenCV localisation reference','Compare dedicated SLAM; optional FilterPy EKF'],
                 ['Synthetic robustness tests','Assess colour errors and outlier robustness']],[246,269]),
              Spacer(1,12),
              P('<b>Source references</b>','SubUB'),
              P('FSDS ROS bridge: https://fs-driverless.github.io/Formula-Student-Driverless-Simulator/v2.2.0/ros-bridge/','SmallUB'),
              P('PythonRobotics educational EKF-SLAM: https://github.com/AtsushiSakai/PythonRobotics/tree/master/SLAM/EKFSLAM','SmallUB'),
              P('FilterPy library: https://github.com/rlabbe/filterpy','SmallUB'),
              P('OpenCV robust affine transform estimator: https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html','SmallUB'),
              P('The attached project ZIP contains complete original Python source, all synthetic CSVs, six figures, generated metrics, tests, documentation and this report. The prototype is for education and offline experimentation, not a validated racing safety system.','SmallUB')]
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print(f'Created {OUT}')
if __name__=='__main__':build()
