# Down-weighting uncertain boundaries in underwater image segmentation

Code and results for a controlled experiment on the SUIM dataset.

**Question:** does it help to give uncertain boundary pixels less weight early in training?

**Answer: no, not in this setup.** Boundary IoU was 0.244 for the proposed method and 0.270 for a plain U-Net, a difference of -2.7 points (95% CI -3.7 to -1.7). Against the same dropout network with a uniform loss, the difference was -0.1 points (95% CI -0.5 to +0.3).

## Results

Eight training conditions, five seeds each (40 runs), scored on the 110 SUIM test images. Values are mean (standard deviation) over seeds.

| Condition | Boundary IoU | Mean IoU |
|---|---|---|
| Aleatoric loss | 0.271 (0.004) | 0.651 (0.009) |
| Plain U-Net | 0.270 (0.005) | 0.648 (0.009) |
| Epistemic up-weighting | 0.252 (0.005) | 0.634 (0.019) |
| Dropout U-Net, uniform loss | 0.245 (0.003) | 0.627 (0.018) |
| **Proposed: scheduled down-weighting** | 0.244 (0.004) | 0.626 (0.014) |
| Constant down-weighting | 0.240 (0.005) | 0.622 (0.020) |
| Distance-based weighting | 0.238 (0.012) | 0.605 (0.044) |
| Entropy-based weighting | 0.232 (0.014) | 0.604 (0.058) |

![Boundary IoU difference between the proposed method and each other condition](analysis/charts/paired_boundary_difference.png)

The full analysis and its limits are in [analysis/analysis.md](analysis/analysis.md).

## What is here

| Path | Contents |
|---|---|
| `experiment/` | Training and scoring code used for the final runs |
| `checks/` | Tests of the losses and metrics, and a check of the uncertainty signal |
| `data/SUIM/split.json` | The exact image split. Images are not included |
| `data/make_split.py` | Script that made the split |
| `runs/suim_final_73da56cf3f/` | Scores and training logs for all 40 final runs, and the combined `results.json` |
| `runs/validation_trials/` | Scores from earlier trials on validation images |
| `analysis/` | Analysis script, report, table and charts |

The 40 trained models (1.9 GB) are not included because of their size.

## Repeat the analysis

This uses the saved scores and needs no graphics card or images.

```
pip install -r requirements.txt
python analysis/build_analysis.py
```

## Repeat the training

1. Get SUIM. These runs used the copy at <https://huggingface.co/datasets/SatwikKambham/suim>. It has 1488 training and validation pairs, fewer than the 1525 reported for the dataset. Its masks are single-channel class numbers from 0 to 7, not RGB.
2. Arrange the files like this:

   ```
   data/SUIM/train_val/images/*.jpg
   data/SUIM/train_val/masks/*.bmp
   data/SUIM/TEST/images/*.jpg
   data/SUIM/TEST/masks/*.bmp
   ```

3. Put the [ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) in `data/weights/`.
4. Try one short run on validation images:

   ```
   python experiment/main.py --pilot --epochs 2 --seeds 0
   ```

5. Run everything. This needs an NVIDIA graphics card:

   ```
   python experiment/main.py
   ```

   By default, no new run starts if it would pass about 5.7 hours in total. Run the command again to continue, or raise the limit with `--budget`.

The final runs used one laptop RTX 4060 with 8 GB. Keep the `.json` files in `runs/` if you want the code to reuse the saved scores. Move that folder away to train everything again.

## Limits

- One dataset, one network and five seeds.
- The design was changed after trials on validation images. `runs/validation_trials/` holds the scores from those trials.
- The test images have now been used, so a changed method needs new test data.
- No robot or control task was tested.

## Dataset and tools

SUIM comes from Islam et al., "Semantic Segmentation of Underwater Imagery: Dataset and Benchmark", IROS 2020 ([arXiv:2004.01241](https://arxiv.org/abs/2004.01241)). Please cite them if you use the data.

AI tools were used to write the experiment code and analyse the results.
