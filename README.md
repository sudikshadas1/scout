# SCOUT: Smart Cat Observation & Unmanned Trap

An edge-AI add-on for humane live traps used in Trap-Neuter-Return (TNR). A camera and a **Raspberry Pi 5** recognize what enters the trap, and the gate closes only for a cat that is fully inside. Everything runs on the Pi, with no Wi-Fi needed.

**CS 4605 Mobile & Ubiquitous Computing · Fall 2026 · Group 29**
Mentor: Christine Taylor · Model team: Sudiksha Das, Henry Poulin · Hardware team: Keshav Sheth, Sowmiyan Nattamai Vijayakumar

Design docs: [SCOUT - Research/Notes](https://docs.google.com/document/d/1BFhBik9DCZgdWnCy8yDcnWfe-6-JuTAZf1hQFuI_Fq8/edit) (High Level Plan, CV Model, Code Base Guide, CV Team Updates, Hardware Notes tabs). "Plan section N" in code comments means the CV Model tab.

### Success criteria

No live animals are trapped this semester.

| Part | Tested on | Target |
| --- | --- | --- |
| Model accuracy | Held-out public camera-trap pictures from unseen locations | **At least 75%** of cats caught (aiming for 80%), **under 5%** of other animals called cats (as low as possible) |
| Trap trials | Staged with props (stuffed animals, tablet photos) | Gate closes for cat props and stays open for non-cat props, decision < 5 s, never reports "cat in trap" while the cat is in the doorway |
| Compute | The Raspberry Pi 5 itself, no Wi-Fi or outside computing | Camera-to-decision time under 5 s (aim under 2 s) |

Prop footage checks the camera, zones, vote and gate. It is not used to report accuracy.

## Status (November 30, 2026)

**Frozen model: E1b**, a YOLO26n detector trained at 640 pixels on Caltech Camera Traps and ENA24. Deploy its NCNN export at **416 pixels** on the **Raspberry Pi 5**, with a **0.35 cat cutoff**, **0.50 for every other class**, and a **3-of-5** vote. The extra compute on the Pi 5 does not change the validated input size.

| Model and operating point | Cat recall | Animal false-positive rate |
| --- | ---: | ---: |
| **E1b, frozen (0.35 / 0.50)** | **69.7% (145/208)** | **4.0% (9/225)** |
| E1b, highest recall under 5% (0.25 / 0.50) | 70.7% (147/208) | 4.9% (11/225) |
| E9, higher classification loss (0.10 / 0.50) | 62.0% (129/208) | 4.9% (11/225) |
| E7, added Wellington cats (0.10 / 0.60) | 59.6% (124/208) | 4.0% (9/225) |

These are single-frame scores from the same 500 public validation pictures at unseen camera locations, using the 416-pixel trap rule with class filtering and a non-cat veto. The animal rate excludes 67 empty frames. At the frozen setting, one empty frame also triggered a cat call (1/67), for 10/292 false positives across all non-cat images. The frozen setting gives up two cat detections to avoid two animal false positives and falls 11 cats short of the 75% recall target. E7 reaches 60.1% at 4.4% in the sweep with a 0.05 cat cutoff, below the deployed detector's 0.10 confidence floor.

The validation sweep does not measure mounted-camera zones, frame voting, servo behavior, or NCNN performance. The held-out test score, Pi 5 latency, and physical staged-trial results are pending verification. See the [CV evidence and experiment history](docs/CV_MODEL_UPDATE.md) and [team freeze notes](https://docs.google.com/document/d/1BFhBik9DCZgdWnCy8yDcnWfe-6-JuTAZf1hQFuI_Fq8/edit?tab=t.14twr6brwq3i).

## How it works

```mermaid
flowchart LR
    PIR[PIR motion sensor] -->|wake| CAM[Pi Camera Module 3<br/>Wide NoIR]
    CAM -->|frame| DET[Detector<br/>YOLO26n, NCNN]
    DET -->|boxes + classes| AGG[Vision aggregator<br/>K-of-N vote, zones]
    AGG -->|VisionReport| GATE[Gate controller]
    PLATE[Pressure plate] --> GATE
    GATE -->|CLOSE / KEEP_OPEN| SERVO[Gate servo]
    GATE --> LED[Status LEDs / alerts]

    subgraph Model team
      DET
      AGG
    end
    subgraph Hardware team
      PIR
      CAM
      PLATE
      GATE
      SERVO
      LED
    end
```

1. **Wake:** the PIR sensor detects motion and the running camera supplies frames to the inference loop, capped at 5 fps by default.
2. **Detect:** YOLO labels each animal as cat, raccoon, opossum, squirrel, dog, other animal or person.
3. **Vote:** the filter drops a weaker label for overlapping boxes when the confidence gap is at least 0.10. Close calls retain both labels. A cat box adds a vote when its bottom edge is inside the trap zone. A detection in the doorway clears the vote history. Three votes in the last five frames are required to report a cat inside.
4. **Decide:** the gate controller combines the vision report, the pressure plate and its safety rules (non-cat cooldown, doorway check, faults).

Vote, cutoffs and zones are set in `edge/vision_config.json`.

### Who owns what

The model team **reports observations**; the hardware team **decides actions**.

| Decision | Owner | Where |
| --- | --- | --- |
| Animal class and box | Model | `edge/vision.py` `Detector` |
| Cat really in trap? Doorway? Non-cat? | Model | `edge/vision.py` `VisionAggregator` |
| Trap and doorway zones | Both | `edge/vision_config.json` (`edge/draw_zones.py`) |
| Close the gate now? | Hardware | `edge/gate.py` `GateController` |
| Servo, LEDs, PIR, plate, power | Hardware | `edge/run_trap.py` |

### Interface

```python
from edge.vision import Detector, VisionAggregator
from edge.gate import GateController, Command

detector = Detector("best_ncnn_model", imgsz=416)
vision = VisionAggregator.from_config()
gate = GateController(require_plate=True)
gate.arm()

report = vision.update(detector.detect(frame))    # model team
status = gate.tick(report, plate_pressed=plate_pressed())   # hardware team
if status.command == Command.CLOSE:
    close_gate()
```

`VisionReport` fields: `cat_in_trap`, `cat_confidence`, `cat_hits`, `animal_in_doorway`, `non_cat`, `non_cat_confidence`, `cat_box`, `n_detections`, `timestamp`.

### Test without a model

`edge/stub.py` sends fake detections through the real vision and gate code. Each token is one frame: `c` cat in trap, `d` cat in doorway, `r` raccoon, `o` opossum, `n` nothing, `f` fault, `p` cat with plate pressed.

```bash
python -m edge.stub --script c,c,c,c,c            # closes on frame 3
python -m edge.stub --script c,c,r,c,c            # raccoon -> cooldown, stays open
python -m edge.stub --script c,c,c,c,p --plate    # closes only when plate pressed
python -m edge.stub --interactive
python -m edge.stub --trials 50                   # 50 simulated trials
```

## Code map

```
data/        dataset tools (PACE)
  common.py, fetch_metadata.py, stats.py   class list, LILA metadata, counts
  splits.py, splits.json                   location-based splits (committed, do not change)
  build_manifest.py, download_images.py    balanced image list, YOLO labels
  validate_dataset.py                      label checks
  build_seen_split.py                      seen-location test split
  make_train_list.py                       cat oversampling, extra footage
  make_grayscale.py                        grayscale training copies (E4)
  add_wellington.py                        Wellington data and a new eval set (E7)
  manifest_report.py                       cats per split, camera, time of day and size
  backyard_labels.csv                      animal and rotation for each video in backyard_camera/ (videos aren't in git)
  add_trap_footage.py                      import labeled prop footage
  video_to_frames.py                       real-animal videos to clip folders and a labeling pool
training/    training and evaluation (PACE)
  train_yolo.py                            train a detector run
  eval.py                                  recall, per-species FPR, threshold sweep
  score_pipeline.py                        scores the trap's rules, saves detections
  train_crop_classifier.py                 E8 crop check
  curve.py                                 best epoch, still improving?
  plot_cat_sizes.py                        chart of cats caught by size, one or more runs
  analyze_errors.py                        why cats are missed
  vote_sim.py                              choose cutoff + K-of-N vote; replay gate on clips
  train_classifier.py                      E2 MobileNetV3 comparison
  slurm/                                   PACE jobs
edge/        runs on the Pi
  vision.py, vision_config.json            detector, aggregator, settings
  gate.py, run_trap.py                     gate controller, main loop + hardware hooks
  stub.py, bench.py                        fake detections, Pi latency
  demo.py, draw_zones.py                   laptop demo/recorder, zone drawing
tests/       python -m pytest tests
docs/        CV model update
results/     one folder per run (metrics kept, weights git-ignored)
```

## Deploy and integrate on Raspberry Pi 5

1. Export the frozen checkpoint on a laptop or PACE and copy the complete NCNN folder to the Pi as `best_ncnn_model/`. Keep the checkpoint and export outside Git.

   ```bash
   yolo export model=results/E1b/weights/best.pt format=ncnn imgsz=416
   ```

2. On 64-bit Raspberry Pi OS, use a Pi 5 camera cable and mount the camera in its final position. Install the runtime and benchmark the actual camera.

   ```bash
   python3 -m venv --system-site-packages .venv
   source .venv/bin/activate
   pip install -r requirements-pi.txt
   python -m edge.bench --model best_ncnn_model --imgsz 416 --runs 200 --out results/pi5_bench.csv
   ```

   Record the median and p95 total frame time. Three consecutive valid frames need roughly 1.67 s per frame or faster to fit within 5 s. Missed frames, startup and hardware response can add time, so measure the real staged response as well.

3. Draw the zones on a frame from the mounted camera. The checked-in polygons are placeholders. The hardware team connects `pir_motion()`, `plate_pressed()` and `apply(status)` in `edge/run_trap.py`. The checked-in plate hook always returns false and the actuator hook only logs.

   ```bash
   python -m edge.draw_zones --image mounted_camera.jpg
   mkdir -p logs
   python -m edge.run_trap --model best_ncnn_model --imgsz 416 --plate 2>&1 | tee logs/trap-session.log
   ```

4. Stage at least 50 prop trials. Check that a cat fully inside with the plate pressed closes the gate. Check that a cat without plate pressure, a cat in the doorway, a non-cat with the plate pressed, an empty trap, and a camera fault all keep it open. Record expected action, observed action, response time and whether vision ever reported a doorway prop as inside. Reset and re-arm between trials as needed. The target is at least 90% correct actions with zero doorway reports of a cat inside. Use real-animal validation pictures for the model score.

### Mounted quality check with photos and weights

Keep the tablet on a stand clear of the gate's path. Put a separate weight on the pressure plate so you can change the plate state without moving the photo. Use several preselected cat, raccoon and opossum photos, and vary display position and lighting. Re-arm and clear the non-cat cooldown between independent trials.

| Staged input | Expected action |
| --- | --- |
| Cat image fully inside, plate pressed | Close |
| Same image and position, plate released | Stay open |
| Cat image in doorway, plate pressed | Stay open, with no cat-in-trap report |
| Raccoon or opossum image, plate pressed | Stay open |
| Empty view or camera fault, plate pressed | Stay open |

For each trial, record the image ID, lighting, position, plate state, vision report, expected and observed gate action, and time to decision. Log any misses before adjusting the setup. If the team calibrates on a few photos, reserve other photos for the scored staged checks. Report staged gate outcomes as integration results.

### Check E1b on more real-animal images

Keep the 500-image Caltech benchmark for comparison. Run the frozen holdout once if still untouched. For an additional dataset, use the camera-held-out Wellington set already prepared by `data/add_wellington.py` if it is available on PACE. The command below scores the frozen 416 export with the existing scorer.

```bash
sbatch training/slurm/run.sbatch python training/score_pipeline.py \
  --model /absolute/path/to/best_ncnn_model --data "$HOME/scratch/scout_data/wct" \
  --split val --n 0 --seed 4605 --imgsz 416 --batch 1 --name E1b_Wellington_NCNN416
```

Report the `trap` row at cat 0.35 / non-cat 0.50 and include the image counts. Wellington checks transfer to new camera views. Use Caltech and additional held-out real raccoon and opossum footage to assess those species because Wellington lacks both. Keep frames from the same clip or camera together and report clip outcomes by species when using video. Preselect the images before viewing model predictions, and keep any examples used for future fine-tuning out of the final evaluation.

### Optional 640-pixel Pi 5 comparison

Keep `best_ncnn_model/` as the frozen 416-pixel export. To prepare a 640-pixel candidate, export the same E1b checkpoint at 640 from a separate working directory so the exporter cannot overwrite the 416 folder. Copy the full 640 export folder to the Pi as `e1b_640_ncnn_model/`.

```bash
# Run from a separate directory containing a copy of E1b's best.pt.
yolo export model=best.pt format=ncnn imgsz=640
```

Run both benchmarks with the mounted camera, the same lighting and the same config. Keep the CSVs separate.

```bash
python -m edge.bench --model best_ncnn_model --imgsz 416 --runs 200 --out results/pi5_bench_416.csv
python -m edge.bench --model e1b_640_ncnn_model --imgsz 640 --runs 200 --out results/pi5_bench_640.csv
```

Before switching deployment sizes, score both exports on the same 500-image validation sample (`--split val --n 500 --seed 4605 --batch 1`) with `training/score_pipeline.py`. Compare the `trap` row at cat 0.35 / non-cat 0.50. Use 640 only if it improves recall at a comparable animal false-positive rate below 5% and meets the mounted-trap timing target. Run the held-out test once after the choice is locked.

## Frozen holdout evaluation

If the team confirms that the test split is still untouched, run this once on PACE using the frozen NCNN export. Read only the `trap` row at cat 0.35 / non-cat 0.50 in `results/FINAL_test/pipeline_sweep.csv`. Record that result without re-selecting cutoffs.

```bash
sbatch training/slurm/run.sbatch python training/score_pipeline.py \
  --model /path/to/best_ncnn_model --data "$HOME/scratch/scout_data" \
  --split test --n 0 --seed 4605 --imgsz 416 --batch 1 --name FINAL_test
```

The historical experiment plan and validation commands are in the [CV model update](docs/CV_MODEL_UPDATE.md).
