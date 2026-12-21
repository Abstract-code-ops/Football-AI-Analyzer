# Football AI — Match Video Analysis (Google Colab)

An end-to-end Google Colab pipeline (`Football_AI_Colab.ipynb`) for automated football (soccer) match analysis. It writes a modular `football_ai.py` library inside Colab, trains a fine-tuned **RF-DETR** detector on merged Roboflow Universe datasets, pairs it with a pretrained 32-keypoint pitch model, tracks players and the ball, clusters teams automatically, computes rule-based events and match statistics, and exports annotated videos, live analytics dashboards, heatmaps, CSV, and Excel reports.

## Features

* **4-class object detection (RF-DETR):** Detects `ball`, `goalkeeper`, `player`, and `referee`. Supports `nano`, `small`, `medium`, and `large` variants and caches the trained checkpoint to Google Drive so training only runs once.

* **Multi-dataset merging & deduplication:** Downloads multiple CC BY 4.0 Roboflow Universe COCO datasets, normalizes class-name typos (e.g., `Goalkeepr`, `ref`), skips datasets missing any of the four classes, and removes near-duplicate frames using 256-bit difference hashing (`dhash`) to prevent train/validation leakage.

* **Pretrained pitch calibration (32 keypoints):** Uses a ready-made YOLOv8 pose model from `roboflow/sports` (`SoccerPitchConfiguration`, 120 m × 70 m pitch) with temporally smoothed RANSAC homography to map pixel coordinates to pitch meters.

* **Player & ball tracking:** Runs `ByteTrackTracker` (from `trackers`) on people and a motion-gated tracker on the ball, interpolating short ball gaps (up to 1 second) for possession and event calculations.

* **Automatic team classification & kit colors:**

  * `siglip` (default): Extracts torso embeddings with `google/siglip-base-patch16-224`, reduces with 3D UMAP, and clusters with KMeans (with automatic outlier/referee separation).

  * `color`: Fast per-crop Lab KMeans shirt-color clustering without downloading SigLIP.

  * Goalkeepers are assigned to the team of their nearest outfield players; `TeamColorAssigner` extracts real kit colors for overlays (falling back to `#00BFFF` / `#FF1493` if kits are too similar).

  * `football_ai.py` also includes an optional `KitClassifier` (`TEAM_METHOD = 'kits'`) that groups players, goalkeepers, and referees jointly into 5 kit clusters.

* **Optional shirt-number OCR & roster mapping:** `EasyOCRNumbers` reads jersey numbers from torso crops and matches them against a `roster.csv` file on Google Drive.

* **Close-up / replay filtering:** `is_play_view()` skips non-pitch frames (close-ups, crowd shots, replays) where green pitch coverage falls below `0.25`.

* **Rule-based match analytics:** Possession %, momentum (per 5-second window), passes (`complete` / `lost`), pass accuracy %, interceptions, shots (with estimated speed in km/h), distance covered (m/km), top speed (km/h), and sprints (≥ 25 km/h).

* **Visualizations & exports:**

  * `dashboard.mp4` (1920×1080): Match view alongside live possession bar and momentum chart, ball-action counters, team/ball heatmaps, and rolling model-confidence metrics.

  * `annotated.mp4`: Match video with team-colored ellipses, player labels, ball triangle/trail, possession HUD, and 2D pitch radar minimap.

  * Heatmaps (PNG) for both teams, the ball, and the top 3 outfield players by screen time.

  * `football_stats.xlsx` (`Team stats`, `Player stats`, `Events` sheets) and `events.csv`.

* **Detector evaluation:** Built-in `evaluate_detector()` computes per-class `AP50`, `AP50_95`, precision, recall, missed count, confusion pairs, overall `mAP50` / `mAP50-95` / `mAP75`, and a confusion matrix plot.

## Prerequisites

* **Google Colab with a GPU runtime** (recommended for RF-DETR training, SigLIP embeddings, and EasyOCR).

* **Google Drive** (mounted at `/content/drive` for dataset checkpoints, roster, and outputs).

* **Roboflow API key** (free tier works): add it in Colab **Secrets** under the name `ROBOFLOW_API_KEY`.

* **Match video file** stored in Google Drive (or uploaded interactively during Section 7).

Dependencies installed automatically in Section 2:

```
pip install "rfdetr[train,loggers]" supervision trackers \
  "git+https://github.com/roboflow/sports.git" \
  umap-learn easyocr roboflow ultralytics gdown openpyxl transformers

```

## Notebook Workflow

1. **Settings** — Configure Drive directory, detector size/epochs, video path, team names, clustering method, duration cap, ball trail length, and label mode.

2. **Install, Drive, code** — Check GPU via `nvidia-smi`, mount Google Drive, install packages, and write `/content/football_ai.py`.

3. **Download and merge datasets** — Pull the latest version of each Roboflow project using `ROBOFLOW_API_KEY`, merge into `/content/data/merged`, and print a deduplication report and class counts.

4. **Train the RF-DETR detector** — Train on `/content/data/merged` with early stopping (`batch_size=4`, `grad_accum_steps=4`, `lr=1e-4`), then save the best checkpoint (`rfdetr_<size>_football_merged.pth`) and `classes.coco.json` to `DRIVE_DIR`. Skips training if the checkpoint already exists on Drive.

5. **Download pitch keypoint model** — Download the pretrained 32-point pitch model (`football-pitch-detection.pt`) via `gdown` and cache it in `DRIVE_DIR`.

6. **Quick check on validation images** — Run the detector and keypoint model on 4 validation images and display boxes, labels, and detected keypoints.

   * **6b. Detector metrics** — Run `evaluate_detector(det, 'valid')` (and optionally `'test'`) to print mAP, precision, recall, and plot the confusion matrix.

7. **Match video, roster, and team split** — Load or upload the match video, create/load `roster.csv`, fit the team classifier on up to 60 sampled play-view frames, and preview kit swatches plus sample crops for Team 0, Team 1, and outliers. Set `SWAP_TEAMS = True` if the two teams are reversed.

8. **Analyse** — Run detection, ByteTrack, homography, optional OCR, possession tracking, event detection, and stats aggregation. Display `team_stats`, `events`, and `player_stats`.

9. **Dashboard video, heatmaps, annotated video, Excel** — Export all heatmaps, `football_stats.xlsx`, `events.csv`, `dashboard.mp4`, and `annotated.mp4` to `{DRIVE_DIR}/outputs/<video_name>/`, then preview the first 30 seconds of `dashboard.mp4` inline.

## Configuration Reference

Settings defined in Section 1 of the notebook:

| Parameter | Default | Description | 
| ----- | ----- | ----- | 
| `DRIVE_DIR` | `'/content/drive/MyDrive/FootballAI'` | Root folder on Google Drive for checkpoints, `roster.csv`, and outputs. | 
| `DET_SIZE` | `'small'` | RF-DETR model size: `'nano'`, `'small'`, `'medium'`, or `'large'`. | 
| `DET_EPOCHS` | `20` | Maximum training epochs (early stopping is enabled). | 
| `VIDEO` | `'/content/drive/MyDrive/FootballAI'` | Path to your match video file on Drive (e.g., `'/content/drive/MyDrive/FootballAI/match.mp4'`), or `''` to upload in Section 7. | 
| `TEAM_NAMES` | `('Ajax', 'Spurs')` | Display names for the two teams. | 
| `SWAP_TEAMS` | `False` | Set to `True` and re-run Section 7 if the clustered teams are swapped. | 
| `TEAM_METHOD` | `'siglip'` | Team classifier: `'siglip'` (SigLIP + UMAP + KMeans) or `'color'` (fast shirt-color KMeans). `'kits'` is also supported in `football_ai.py`. | 
| `MAX_SECONDS` | `None` | Analyze only the first `N` seconds (`None` processes the full video). | 
| `BALL_TRAIL` | `15` | Number of frames of ball trajectory trail to draw (`0` disables the trail). | 
| `LABEL_MODE` | `'team_role'` | `'team_role'` (`Ajax player`), `'number'` (`Ajax player #10`), or `'name'` (`Ajax player #10 Name` from `roster.csv`). | 

> **Note:** Update `VIDEO` from the default folder path to a specific video file path (e.g., `.mp4`) or set `VIDEO = ''` to trigger the Colab file upload prompt.

## Detection Datasets

Section 3 merges the latest version of the following CC BY 4.0 Roboflow Universe projects:

| Workspace | Project | 
| ----- | ----- | 
| `roboflow-jvuqo` | `football-players-detection-3zvbc` | 
| `alexzaneratto` | `football-player-detect-zjoxy` | 
| `mihailo` | `smart-football-object-detection-icwha` | 
| `old-storm-hhcgf` | `soccer-f6mhl` | 
| `roboflow-jvuqo` | `football-players-detection-2frwp` | 

If a project fails to download or lacks any of the four required classes (`ball`, `goalkeeper`, `player`, `referee`), it is skipped and reported in the summary table.

## Roster File Format

If `{DRIVE_DIR}/roster.csv` does not exist, Section 7 generates a template you can edit before re-running:

```
team,number,name
Ajax,1,Home keeper
Ajax,10,Home captain
Spurs,1,Away keeper
Spurs,9,Away striker

```

`team` values must match the names in `TEAM_NAMES` (case-insensitive).

## Output Structure

Cached models and config in `{DRIVE_DIR}/`:

* `rfdetr_<DET_SIZE>_football_merged.pth` — Fine-tuned RF-DETR weights

* `classes.coco.json` — Category mapping used by the detector

* `football-pitch-detection.pt` — Pretrained 32-keypoint pitch pose model

* `roster.csv` — Player shirt number to name mapping

Per-video outputs in `{DRIVE_DIR}/outputs/<video_stem>/`:

* `dashboard.mp4` — 1920×1080 live analytics dashboard video

* `annotated.mp4` — Annotated match video with HUD and 2D radar

* `heatmap_<team0>.png`, `heatmap_<team1>.png`, `heatmap_ball.png` — Activity heatmaps

* `heatmap_<player>.png` — Heatmaps for the top 3 outfield players by screen time

* `football_stats.xlsx` — Workbook with `Team stats`, `Player stats`, and `Events` tabs

* `events.csv` — Raw detected pass, interception, and shot log

## Notes & Limitations

* **Shirt numbers** are only read when a player is at least `min_ocr_height` (`60 px`) tall and accepts a number only after `ocr_min_votes` (`3`) matching reads (and ≥ 60% agreement; `'1'` is ignored for non-goalkeepers). Wide tactical camera shots often show none. Close broadcast angles work best.

* **Pitch calibration** needs at least `4` pitch keypoints above `0.5` confidence. Without calibration, possession falls back to pixel distance (`45 px`), and distance, speed, sprints, shots, and heatmaps are skipped.

* **Rule-based events** (passes, interceptions, and shots) are inferred from possession changes and ball speed/direction. Expect occasional missed or extra events around crowded play. Review `events.csv` before quoting exact totals.
