
# SCOUT E1b — Raspberry Pi Reference Images

This collection contains camera-trap images used to verify that the Raspberry Pi implementation of E1b produces results consistent with the reference NCNN model on PACE.

## Model configuration

- Model: E1b
- Format: NCNN
- Input resolution: 416 × 416
- Cat confidence threshold: 0.25
- Non-cat confidence threshold: 0.50
- Decision rule: `trap` (single-frame)
- Overlapping detections: filtered using the SCOUT vision configuration

## Image collection

### Cats

- `cats/all/`: 147 cat images accepted by the original PyTorch evaluation.
- 139 of these also passed NCNN verification.
- Eight did not pass NCNN verification and are retained for debugging.
- `cats/featured/`: 25 selected NCNN-verified cats for demonstration testing.

The featured examples include:
- 5 daytime and 20 nighttime images
- Small, medium, and tiny cats
- Images from three camera locations

### Other animals

- `raccoon/`: 20 examples
- `opossum/`: 20 examples
- `dog/`: 11 examples
- `other_animal/`: 20 examples

All 71 selected non-cat examples passed the collection's NCNN verification checks.

## Results files

- `results.csv`: Original candidate list and PyTorch confidence scores
- `ncnn_verified.csv`: NCNN predictions, confidence scores, and verification outcomes
- `featured_cats.csv`: Featured cat filenames and metadata

## Testing instructions

1. Begin with the 25 images in `cats/featured/`.
2. Run each image through the Raspberry Pi's E1b NCNN model at 416 × 416.
3. Compare the detected classes, confidence scores, and boxes with the reference results.
4. Repeat with the raccoon, opossum, dog, and other-animal images.
5. Record any discrepancies for investigation.

For a fair comparison, use the same preprocessing and confidence settings on PACE and the Raspberry Pi.

These images were selected because the reference model previously performed well on them. They are intended for integration testing, not as an independent accuracy benchmark.

The single-frame evaluation does not test trap-zone geometry, multi-frame voting, camera capture, or physical trap actuation.

## Dataset attribution

Images are from the Caltech Camera Traps dataset, accessed through LILA BC.

Sara Beery, Grant Van Horn, Pietro Perona.
"Recognition in Terra Incognita."
ECCV 2018.

Dataset: https://lila.science/datasets/caltech-camera-traps

License: Community Data License Agreement — Permissive 1.0.
https://cdla.dev/permissive-1-0/
