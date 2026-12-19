# Bad Apple!! in satellite imagery

Every frame of *Bad Apple!!* replaced by the closest-matching crop of real satellite imagery of Earth. Lakes stand in for apples, coastlines trace silhouettes, and cloud banks fill the white.

The rendered video is a 1920×1080 dashboard:
- the original frame next to its satellite match
- the match score and how each part of it scored
- a world map marking where the crop was taken
- the score over the whole video

The crops are only cut, moved, zoomed, rotated or mirrored. Their colours and pixels are never altered to look more like the frame.

## How it works

1. **Download** (`download_tiles.py`): pulls true-colour previews of Sentinel-2 and Landsat 8/9 scenes from four free sources. Low-contrast images are skipped, since they can't give usable crops.
2. **Index** (`matcher`, `index`): cuts every image into many 4:3 crops at several sizes, in 8 orientations. Each crop is stored as small brightness, edge and two-tone maps, about 21 million crops for 49,000 images.
3. **Match** (`match`): scores every video frame against every crop on the GPU and keeps the best 32 per frame.
4. **Refine** (`--refine`): lines each candidate's main shape up with the frame's, then fine-tunes position, size and angle.
5. **Pick and render** (`clip`, `all`): chooses each frame's crop, smooths the movement, and renders the video with sound.

### The matching score

Each part is 0–100%. The matching score is their weighted average.

| Part | What it measures |
|---|---|
| `ncc` | The brightness pattern lines up: dark where the frame is dark, with strong contrast (32×24). |
| `edge` | The frame's edges are in the crop, at full strength, with few strong extra ones. |
| `tone` | The share of the picture with the right tone: dark on black, light on white (48×36). |
| `shape` | How well the crop's dark and light areas cover the frame's main shape (96×72, refine only). |
| `contrast` | Ranking only: a strong dark/light difference in the crop. It can be negative. |

The weights can be set by hand, or learned from your own picks with `tune`. That opens a local web page where you pick the best crop for a frame from several candidates.

### Choosing crops over time

Picking each frame's best match on its own makes the picture flicker. `--sequence` picks matches for the whole video at once:
- **How it works:** it uses dynamic programming (Viterbi) over each frame's candidates. Every change to a different satellite image costs points.
- **The effect:** while the silhouette moves, the same image tends to stay on screen and follow it. Smoothing then turns small crop movements into a gliding camera.

## Requirements

- Windows with an AVX2 CPU. The project uses the Windows OpenCV and CUDA packages.
- [.NET 11 SDK](https://dotnet.microsoft.com/)
- An NVIDIA GPU with a recent driver for fast matching (optional; `--cpu` runs it on the CPU). The TorchSharp CUDA package is a one-time download of about 2–3 GB.
- [ffmpeg](https://ffmpeg.org/) for sound and H.264 output (`winget install Gyan.FFmpeg`). Without it, clips are rendered silent.
- Python 3 for the downloader:
  ```
  pip install numpy pillow requests pystac-client
  ```
- A copy of the *Bad Apple!!* video. It isn't included in this repository.

Downloaded tiles, the index and all outputs are not in the repository either. They are large, and the steps below recreate them.

## Usage

### 1. Download satellite images

From the project folder:

```
python download_tiles.py
```

- **Sources:** by default it uses all four: `copernicus`, `earthsearch`, `planetary-s2` and `planetary-landsat`. Name some of them to use only those.
- **Size limit:** it saves to `satellite_tiles/` and stops at 30 GB. Change the limit with `--max-gb N`.
- **Stopping:** press Ctrl+C at any time. A restart skips everything already downloaded.

### 2. Match and render

Put the video in the project folder; the newest video file there is used, or name one with `--video <file>`. Then, from `matcher/`:

```
dotnet run -c Release -- all full --refine --sequence 4
```

This indexes any new images, matches, refines, writes contact sheets, and renders the whole video.

### Commands

| Command | What it does |
|---|---|
| `index` | Index images downloaded since the last run. |
| `match` | Find the best 32 crops for every frame (`output/data/matches.csv`). |
| `refine` | Align and fine-tune the candidates in `matches.csv` (or add `--refine` to `match` / `all`). |
| `clip full` / `clip FROM-TO ...` | Render the whole video, or frame ranges, from the existing matches. |
| `sheet [best\|flat]` | Contact sheet of frames next to their matches. |
| `all [full\|FROM-TO ...]` | `index` + `match` + sheets, then render the clips. |
| `tune` | Learn the weights from your picks in a local web page. |
| `rate` / `learn` | The older pairwise version of tuning. |

### Options

| Option | Meaning |
|---|---|
| `--w-ncc`, `--w-edge`, `--w-tone`, `--w-shape`, `--w-contrast` | Weights of the score parts. |
| `--learned` | Use the weights saved by `tune`. |
| `--refine` | Refine after matching (needed for `shape`). |
| `--sequence [COST]` | Choose matches for the whole video at once; higher cost = fewer image changes (default 4). |
| `--lowframe N` / `--d-lowframe N [--threshold P]` | Older ways to hold a match over groups of frames. |
| `--smooth S` | Smoothing of refined crops over frames (default 2; 0 = off). |
| `--simple` | Plain side-by-side video instead of the dashboard. |
| `--video <file>` | Which video to use. |
| `--cpu` | Match on the CPU instead of the GPU. |

Weights only take effect in `match` and `all`. `clip` renders whatever `matches.csv` already holds.

## Output

```
output/
  data/      matches.csv, learned_weights.txt, feedback.jsonl, tune_pool.bin
  results/   video.mp4, clip_FROM-TO.mp4, contact_sheet.png, best_matches.png
```

## Imagery

Imagery comes from Copernicus Sentinel-2 (ESA), via the Copernicus Data Space Ecosystem, Element 84 Earth Search and Microsoft Planetary Computer, and from Landsat 8/9 (USGS/NASA), via Microsoft Planetary Computer. I couldn't upload the full scraped images here (Because its 45 gb) so I guess you will have to scrape again from the start if you want to render one yourself.

## Contribution

Any contribution is more than welcome from my end. I even went out of my way to write detailed comments on code to make your contributions easier. With one small request - I don't mind you using AI to code, if you review your code before you make a pull request and you have at least some coding experience to tell when AI is writing bullshit.

Oh and if you are a good developer, please take a look at the tuning algorithm, I cant  get it to work well no matter what I do 😭