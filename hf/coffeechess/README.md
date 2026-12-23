---
license: cc-by-nc-4.0
pretty_name: CoffeeChess
task_categories:
  - image-classification
tags:
  - chess
  - computer-vision
  - image-to-fen
  - youtube
size_categories:
  - 10K<n<100K
configs:
  - config_name: frames
    default: true
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/validation.jsonl
      - split: test
        path: data/test.jsonl
  - config_name: games
    data_files:
      - split: train
        path: games/train.jsonl
      - split: validation
        path: games/validation.jsonl
      - split: test
        path: games/test.jsonl
dataset_info:
  - config_name: games
    features:
      - name: id
        dtype: string
      - name: video_id
        dtype: string
      - name: youtube_url
        dtype: string
      - name: game
        dtype: int64
      - name: moves
        sequence: string
      - name: san
        sequence: string
      - name: move_frames
        sequence: int64
      - name: move_times
        sequence: float64
      - name: final_fen
        dtype: string
      - name: pawns_left
        list:
          - name: ply
            dtype: int64
          - name: swapped_at
            dtype: float64
---

# CoffeeChess

Frames of blitz games played outdoors and in cafés, from the YouTube channel
[CoffeeChess](https://www.youtube.com/@CoffeeChess), each labelled with the position on the board as a FEN. The labels
are read from the 2D board shown in the video.

| Split | Frames | Positions | Games | Videos |
| :--- | ---: | ---: | ---: | ---: |
| train | 15,645 | 5,395 | 146 | 142 |
| validation | 2,063 | 725 | 18 | 18 |
| test | 1,992 | 705 | 16 | 16 |

No video is in two splits, but the same players, tables and boards appear in many videos.

**The dataset holds no images.** Each row names a YouTube video, a frame and the board region to crop. To make the
crops (needs ffmpeg):

```bash
uv run crop_coffeechess.py --out coffeechess_crops
```

They load with `datasets.load_dataset("imagefolder", data_dir="coffeechess_crops")`.

<details>
<summary>Frame fields</summary>

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | string | `<video_id>_<frame>`, unique |
| `video_id` | string | The YouTube video id |
| `youtube_url` | string | `https://www.youtube.com/watch?v=<video_id>` |
| `game` | int | Which game of the video, from 1 |
| `frame` | int | The frame's index in the video, from 0, decoding every frame in order |
| `time` | float | The frame's time in the video, in seconds (`frame / fps`) |
| `fen` | string | The piece placement, the first field of a FEN (`rnbqkbnr/pppppppp/8/...`), rank 8 first |
| `ply` | int | Moves played to reach the position (1 after White's first move) |
| `since_move` | float | Seconds since the board changed to this position |
| `until_move` | float or null | Seconds until the board next changes; null for a game's last position |
| `board_box` | int[4] | The board region to crop, `[x, y, width, height]` in the video's pixels, within the frame |
| `overlay_box` | int[4] | The 2D board's region, `[x, y, width, height]`. It shows the answer, so any part of it inside the crop is blacked out |
| `video_width`, `video_height` | int | The size of the video the boxes are for (1920 × 1080) |
| `fps` | float | The video's frame rate |
| `model_agreement` | int | Squares (of 64) that a chess-reading model read as the label says |
| `crop_hash` | string | A 64-bit difference hash of the crop (`dhash` in `crop_coffeechess.py`), as 16 hex digits |

</details>

<details>
<summary>Game fields (<code>games</code>)</summary>

One row per game with frames in the split.

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | string | `<video_id>_game_<game>` |
| `video_id`, `youtube_url`, `game` | | As in `frames` |
| `moves` | string[] | The moves, in UCI (`e2e4`) |
| `san` | string[] | The same moves in SAN (`e4`) |
| `move_frames` | int[] | The frame of the video at which the 2D board showed each move |
| `move_times` | float[] | The same, in seconds |
| `final_fen` | string | The piece placement after the last move |
| `pawns_left` | object[] | Promotions where the pawn was left on the board: `ply`, and `swapped_at`, the second it was swapped for the new piece, or null if it stood until its square next changed |

</details>

<details>
<summary>How the frames were chosen</summary>

- Each position gives up to 3 frames and each game up to 150, none from 2 s before a move to 0.5 s after it.
- Most board regions were found by a detector, and the rest drawn by hand.
- Games were left out if their last position didn't match the 2D board, or a chess-reading model disagreed with too
  many of their labels.

</details>

## License

Labels, metadata and crop script: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The videos belong to
CoffeeChess and are not redistributed.
