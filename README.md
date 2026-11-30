# SCOUT: Smart Cat Observation & Unmanned Trap

An edge-AI add-on for humane live traps used in Trap-Neuter-Return (TNR). A camera and a **Raspberry Pi 5** recognize what enters the trap, and the gate closes only for a cat that is fully inside. Everything runs on the Pi, with no Wi-Fi needed.

**CS 4605 Mobile & Ubiquitous Computing · Fall 2026 · Group 29**
Mentor: Christine Taylor · Model team: Sudiksha Das, Henry Poulin · Hardware team: Keshav Sheth, Sowmiyan Nattamai Vijayakumar

Team schedule and owners are in [Final Week](https://docs.google.com/document/d/1BFhBik9DCZgdWnCy8yDcnWfe-6-JuTAZf1hQFuI_Fq8/edit?tab=t.dp6j221snlvb). Use the [Demo & Testing Plan](https://docs.google.com/document/d/1BFhBik9DCZgdWnCy8yDcnWfe-6-JuTAZf1hQFuI_Fq8/edit?tab=t.9ygp2yxxmqa6) for photo filenames, trial order, and user testing.

### Success criteria

No live animals are trapped this semester.

| Part | Tested on | Target |
| --- | --- | --- |
| Model accuracy | Held-out public camera-trap pictures from unseen locations | **At least 75%** of cats caught (aiming for 80%), **under 5%** of other animals called cats (as low as possible) |
| Trap trials | Staged with props (stuffed animals, tablet photos) | Gate closes for cat props and stays open for non-cat props, decision < 5 s, never reports "cat in trap" while the cat is in the doorway |
| Compute | The Raspberry Pi 5 itself, no Wi-Fi or outside computing | Camera-to-decision time under 5 s (aim under 2 s) |

Prop footage checks the camera, zones, vote and gate. It is not used to report accuracy.

## Model freeze and readiness

**E1b is finalized for the prototype.** It is a YOLO26n detector trained at 640 pixels on Caltech Camera Traps and ENA24. Deploy its NCNN export at **416 pixels** on the **Raspberry Pi 5**, with a **0.35 cat cutoff**, **0.50 for every other class**, and a **3-of-5** vote. Physical integration and final evaluation are pending.

**Why 416 on the Pi 5?** The team originally chose a smaller input to reduce inference work on the Pi 3. A square 416 input contains about 58% fewer pixels than 640, giving the vote more time to collect qualifying frames. The actual Pi 3 speedup was unmeasured. On the Pi 5, 416 remains the demo default because it has the strongest recorded result under SCOUT's single-frame trap rule. The older 640 run scored cat boxes alone.

| Model and operating point | Cat recall | Animal false-positive rate |
| --- | ---: | ---: |
| **E1b, frozen (0.35 / 0.50)** | **69.7% (145/208)** | **4.0% (9/225)** |
| E1b, highest recall under 5% (0.25 / 0.50) | 70.7% (147/208) | 4.9% (11/225) |

These single-frame scores use the same 500 public validation pictures from unseen camera locations and the 416-pixel trap rule. The frozen setting gives up two cat detections to avoid two animal false positives and falls 11 cats short of the 75% recall target. One of 67 empty frames triggered a cat call. See the [full experiment results](docs/CV_MODEL_UPDATE.md).

**Next for the demo**

1. CV retrieves E1b from PACE, exports it at 416, and hands the full NCNN folder to hardware.
2. Hardware mounts and wires the trap. Both teams calibrate zones, benchmark the Pi 5, and complete the staged trials.
3. The team pilots user testing and records a backup demo. CV runs the held-out evaluation once after confirming the split is untouched.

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

### Henry and Sudiksha — get the model from PACE and hand it off

1. Henry confirms that `~/scout/results/E1b/weights/best.pt` exists on PACE. If it is in another teammate's account, have that teammate copy it to approved team storage.
2. On a laptop with PACE access and Ultralytics installed, run the following from a fresh working directory. Replace the username with the account that has access to the checkpoint.

   ```bash
   scp YOUR_GT_USERNAME@login-ice.pace.gatech.edu:~/scout/results/E1b/weights/best.pt ./best.pt
   yolo export model=best.pt format=ncnn imgsz=416
   tar -czf e1b-416-ncnn.tar.gz best_ncnn_model
   ```

3. Back up `best.pt` and send the 416 archive to Keshav and Sowmiyan immediately through team storage. Include the SCOUT commit used for the handoff. Keep weights and exports outside Git.
4. **Optional after handoff.** If comparison work can run without delaying integration, export 640 separately on the laptop.

   ```bash
   cp best.pt e1b_640.pt
   yolo export model=e1b_640.pt format=ncnn imgsz=640
   tar -czf e1b-640-ncnn.tar.gz e1b_640_ncnn_model
   ```

   Share the 640 archive separately. For comparison, copy both archives to PACE, extract them into `~/scout`, and submit both jobs from there.

   ```bash
   sbatch training/slurm/run.sbatch python training/score_pipeline.py \
     --model "$PWD/best_ncnn_model" --data "$HOME/scratch/scout_data" \
     --split val --n 500 --seed 4605 --imgsz 416 --batch 1 --name E1b_NCNN_val416
   sbatch training/slurm/run.sbatch python training/score_pipeline.py \
     --model "$PWD/e1b_640_ncnn_model" --data "$HOME/scratch/scout_data" \
     --split val --n 500 --seed 4605 --imgsz 640 --batch 1 --name E1b_NCNN_val640
   ```

   Compare the `trap` row at cat 0.35 / other classes 0.50 in each `results/<name>/pipeline_sweep.csv`. Share recall and animal false positives as counts and percentages.

### Keshav and Sowmiyan — install and run on the Pi

1. On 64-bit Raspberry Pi OS, clone the repo or update the existing checkout to `main`. Copy the archive to `~/scout/` before extracting it. Connect the camera with the Pi 5 cable and mount it in its final position.

   ```bash
   if [ ! -d ~/scout/.git ]; then
     git clone https://github.com/sudikshadas1/scout.git ~/scout
   fi
   cd ~/scout
   git switch main
   git pull --ff-only
   tar -xzf e1b-416-ncnn.tar.gz
   python3 -m venv --system-site-packages .venv
   source .venv/bin/activate
   python -m pip install -r requirements-pi.txt
   python -m edge.bench --model best_ncnn_model --imgsz 416 --runs 200 --out results/pi5_bench_416.csv
   ```

   If the camera or export fails here, resolve that before connecting the actuator. Record median and p95 total frame time.

2. Wire and verify `pir_motion()`, `plate_pressed()` and `apply(status)` in `edge/run_trap.py`; the checked-in plate hook returns false and the actuator hook only logs. Use a frame from the mounted camera to replace the placeholder zones. Keep the frozen cutoffs and vote.

   ```bash
   python -m edge.draw_zones --image mounted_camera.jpg
   mkdir -p logs
   python -m edge.run_trap --model best_ncnn_model --imgsz 416 --plate 2>&1 | tee logs/trap-416.log
   ```

3. Rehearse and record a backup at 416. Run the [50 staged trials](https://docs.google.com/document/d/1BFhBik9DCZgdWnCy8yDcnWfe-6-JuTAZf1hQFuI_Fq8/edit?tab=t.9ygp2yxxmqa6) and report the actual count. Target at least 90% correct gate actions, zero doorway reports of a cat inside, and a decision under five seconds.

4. **Optional mounted comparison.** If 640 is ready without delaying the demo, stop the 416 session and run these commands from the same Pi checkout with the camera, zones, lighting, photos and plate conditions fixed.

   ```bash
   tar -xzf e1b-640-ncnn.tar.gz
   python -m edge.bench --model e1b_640_ncnn_model --imgsz 640 --runs 200 --out results/pi5_bench_640.csv
   python -m edge.run_trap --model e1b_640_ncnn_model --imgsz 640 --plate 2>&1 | tee logs/trap-640.log
   ```

   Keep 416 unless 640 improves recall at a comparable animal false-positive rate below 5% and meets mounted timing. If the team switches, complete the staged-trial plan on the selected setup.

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

## Future steps

1. Use misses on additional real images and clips to identify which species, lighting or camera views need work.
2. Test one training change at a time. Start with fine-tuning E1b on targeted real-animal images while retaining representative examples from the original class mix.
3. Promote a candidate only when it improves recall at a comparable animal false-positive rate below 5% and meets the mounted Pi timing target. Keep the original validation benchmark and hold out entire cameras or clips.

### Check E1b on more real-animal images

Keep the 500-image Caltech benchmark for comparison. Run the frozen holdout once if still untouched. For an additional dataset, use the camera-held-out Wellington set already prepared by `data/add_wellington.py` if it is available on PACE. The command below scores the frozen 416 export with the existing scorer.

```bash
sbatch training/slurm/run.sbatch python training/score_pipeline.py \
  --model /absolute/path/to/best_ncnn_model --data "$HOME/scratch/scout_data/wct" \
  --split val --n 0 --seed 4605 --imgsz 416 --batch 1 --name E1b_Wellington_NCNN416
```

Report the `trap` row at cat 0.35 / non-cat 0.50 and include the image counts. Wellington checks transfer to new camera views. Use Caltech and additional held-out real raccoon and opossum footage to assess those species because Wellington lacks both. Keep frames from the same clip or camera together and report clip outcomes by species when using video. Preselect the images before viewing model predictions, and keep any examples used for future fine-tuning out of the final evaluation.

## Frozen holdout evaluation

After locking the deployment size, confirm the test split is still untouched and run this once on PACE. The command shows the default 416 export. If 640 was selected, change both the model folder to `e1b_640_ncnn_model` and `--imgsz` to `640` before submitting. Read only the `trap` row at cat 0.35 / non-cat 0.50 in `results/FINAL_test/pipeline_sweep.csv`.

```bash
sbatch training/slurm/run.sbatch python training/score_pipeline.py \
  --model /path/to/best_ncnn_model --data "$HOME/scratch/scout_data" \
  --split test --n 0 --seed 4605 --imgsz 416 --batch 1 --name FINAL_test
```

The historical experiment plan and validation commands are in the [CV model update](docs/CV_MODEL_UPDATE.md).
