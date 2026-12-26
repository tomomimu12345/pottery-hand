# pottery-hand

[English](README.md) | 日本語

物理エンジン Newton 1.9.0 の中で、2本の Shadow Hand がろくろで粘土の器を作る。
手は回るろくろの上の粘土の塊を土殺しで3回締め上げては押し下げ、芯出し、裾の封じ、円錐、穴あけを行い、3回の引き上げと縁押さえで壁を上げる。
粘土は弾塑性の連続体で、陰的な物質点法（MPM）で計算した。
職人の柔らかい素材の扱いを多指ハンドで再現し、力、指の間隔、速さを数値で示して、器の縁の高さ、壁の厚さのそろい方、失敗の有無で評価することが目的である。
Physical AI 応用2講座の最終課題である。

[![動画](https://img.youtube.com/vi/NUMpKmZv6co/maxresdefault.jpg)](https://youtu.be/NUMpKmZv6co)

動画: https://youtu.be/NUMpKmZv6co

## 結果

1回の計算は、90 rpm で回るろくろの上の円柱の塊（半径 46 mm、高さ 34 mm、0.44 kg）から始まる。
土殺し、芯出し、裾の封じ、円錐、穴あけは力で制御する。
引き上げは指の間隔を位置で指令し、力は触れたことの検出、挟む力の上限、触れなくなったときの終了にだけ使う。
最終の手順は全解像度（粒子 114,642 個、間隔 1.25 mm）で、触覚と手首の力覚センサ（`tactile_wrist`）を使い、引き上げの指の間隔の下限と上げる速さはベイズ最適化で選んだ。
土殺しでは、手のひらを内へ 0.25 rad 傾けて塊を先のとがった柱に絞ってから押し下げる動きを3回行う。
その後の芯出しでは手のひらを傾けず、各引き上げでは縁の手前 20 mm で指の間隔を 4 mm 開く。
粘土を軸の上に置いた場合と、軸から 5 mm ずらして置いた場合の2通りを計算し、比較のため土殺しを行わない回も載せた。

| | 軸の上 | 5 mm ずらす | 軸の上、土殺しなし | 5 mm ずらす、土殺しなし |
|---|---|---|---|---|
| 仕上げ前の重心のずれ [mm] | 0.65 | 0.42 | 0.06 | 3.2 |
| 仕上げ前の縁の高さ（中央値） [mm] | 87.7 | 84.3 | 89.1 | 92.7 |
| 仕上げ前の縁の高低差 [mm] | 4.4 | 3.1 | 2.5 | 25.0 |
| 壁の厚さ [mm] | 7.94 ± 1.05 | 7.89 ± 0.98 | 7.62 ± 0.70 | 8.95 ± 1.79 |
| 失った粘土 | 0.53 % | 0.05 % | 0.41 % | 0.88 % |
| 目的関数 J | 59.3 | 60.8 | 67.5 | 24.1 |
| 失敗の判定 | なし | なし | なし | 重心のずれ |

目的関数 J は、仕上げの前の縁の高さから、壁のむら、壁の平均と 6 mm の差、縁の開き、ねじれ、外側の薄い層、失った粘土、縁の高さのばらつきの罰則を引いた値である（`src/pottery_hand/evaluation/bo.py`）。
最終の全解像度の2回の設定は `configs/final/e008_knead_easerim_axis_full.json` と `configs/final/e008_knead_easerim_off5_full.json` で、`configs/final/` のほかのファイルは比較に使った前の版である（`e008_axis_full.json` が土殺しなしの回）。

中間の解像度では、最終の手順はずれ 0 mm と 5 mm で成功し、10 mm では2回のうち1回成功した。
15 mm までは土殺しで塊を軸に寄せられたが、失敗した回では引き上げで外側の指が壁の表面をはがし、粘土を 1 % 以上失った。
そのため、確実に器を作れるのはずれ 5 mm までである。

## 限界

- 壁は約 7.9 mm で実際の手びきの 5〜7 mm より厚く、表面も波打っている（縁の高低差 3〜4 mm、壁の厚さの標準偏差約 1 mm）。
- 粒子の間隔は 1.25 mm、格子の間隔は 2.5 mm で、厚さ 8 mm の壁は格子3つ分ほどしかない。粘土は速さによらないフォン・ミーゼス型の塑性に引張の上限を加えたモデルで、硬化、粘性、水の効果は入っていない。
- 制御は力をセンサのモデルから読むが、粘土の形（縁の高さ、壁の半径、芯出しを終える判定、置き位置のずれ）は粒子から直接取っている。実機では、これらをカメラや距離センサで測る必要がある。
- 手は指令どおりに動き、腕、モータの動特性、トルクの上限はない。ろくろの回転も負荷で落ちない。約 215 秒の動作の計算に 3〜4 時間かかる。

## 必要なもの

- CUDA ドライバの入った NVIDIA の GPU。本課題では WSL2（Ubuntu）上で RTX 5070 Laptop GPU（8 GB、ドライバ 591.86）を使い、最終の1回に約3時間かかった。
- [uv](https://docs.astral.sh/uv/)。`pyproject.toml` と `uv.lock` に従って、Python 3.12 と版を固定したパッケージ（Newton 1.9.0、NVIDIA Warp 1.20.1、NumPy、SciPy、Matplotlib、trimesh、PyYAML、scikit-learn、pyglet）を入れる。
- 動画の描画に使う、パスの通った `ffmpeg`。

## インストール

```bash
# uv がなければ入れる（ほかの入れ方は uv の説明書を参照）
curl -LsSf https://astral.sh/uv/install.sh | sh
# ffmpeg（Ubuntu の例）
sudo apt install ffmpeg

git clone https://github.com/tomomimu12345/pottery-hand.git
cd pottery-hand
uv sync                      # Python 3.12 と固定した版のパッケージで .venv を作る
uv run python -c "import warp as wp; wp.init(); print(wp.get_cuda_devices())"   # GPU が表示されることを確かめる
```

以下のコマンドはすべて、リポジトリの一番上で `uv run` を付けて実行する。`uv run` は上で作った環境を使う。

## 1回分を計算する

リポジトリの一番上で実行する。
各回の出力フォルダには、`metrics.json`（パラメータと要約）、`log.json`（1コマごとの記録）、粒子のスナップショット、描画した動画ができる。

```bash
mkdir -p logs
# 最終の2回（ベイズ最適化で選んだ点に土殺しを加えた手順）。軸の上と、軸から 5 mm ずらした場合
uv run python -u scripts/run/run_episode.py --config configs/final/e008_knead_easerim_axis_full.json \
    --out out/transfer/e008_knead_easerim_axis_full > logs/e008_knead_easerim_axis_full.log 2>&1
uv run python -u scripts/run/run_episode.py --config configs/final/e008_knead_easerim_off5_full.json \
    --out out/transfer/e008_knead_easerim_off5_full > logs/e008_knead_easerim_off5_full.log 2>&1
uv run python scripts/run/summarize_episode.py out/transfer/e008_knead_easerim_axis_full   # 結果の表の数値

# 中間の解像度（粒子 41,173 個、2〜3 時間）での最終の手順の短い確認。粒子の間隔をコマンドラインから変える
uv run python -u scripts/run/run_episode.py --config configs/final/e008_knead_easerim_axis_full.json \
    --out out/check_medium --set clay.spacing=0.00175 clay.voxel=0.0035 > logs/check_medium.log 2>&1
uv run python scripts/run/summarize_episode.py out/check_medium
```

すべてのパラメータとその既定値は `src/pottery_hand/config.py` にある。
YAML ファイルは `base:` で別のファイルを指定して一部だけを変えられ、`--set key=value` で個々の値を変えられる。

## ベイズ最適化を実行する

ベイズ最適化は、3回の引き上げの指の間隔の下限と上げる速さを探す（`src/pottery_hand/evaluation/bo.py` の `bo.SPACE`）。
各評価は、中間の解像度の1回分で穴をあけた後の塊から始め、3回の引き上げ、縁押さえ、仕上げを計算する（`configs/bo_medium_gap.yaml`、1回約 55 分）。
`run_bo.py --res medium_gap` はこの塊を `out/diag/medium_defaults1217/marks.npz` から読むので、先にそこへ中間の解像度の1回分を計算しておく。
公開した探索では、軸から 5 mm ずらして置いた塊を使った。

```bash
uv run python -u scripts/run/run_episode.py --config configs/medium.yaml --out out/diag/medium_defaults1217 \
    --set clay.offset=0.005 --no-render
uv run python -u scripts/run/run_bo.py --res medium_gap --n-sobol 5 --n-total 15 > logs/bo_gap3.log 2>&1
```

評価の結果は `results/bo_gap3/evals.csv` に追記され、途中で止めても最後に終わった行の次から再開する。

## フォルダの構成

| 場所 | 中身 |
|---|---|
| `src/pottery_hand/` | パッケージの入口。`episode.py`（計算のループ、力の測定と記録、スナップショット）、`config.py`（全パラメータと既定値）、`render.py`（粘土の表面と手の描画） |
| `src/pottery_hand/sim/` | 場面を作る。`scene.py`（ろくろ、粘土、道具、ソルバ）、`hands.py`（Shadow Hand の読み込み、運動学、配置）、`geometry.py`（四元数と形状のサンプル）、`separation.py`（手どうし、手とろくろの隙間） |
| `src/pottery_hand/control/` | 手を動かす。`phases.py`（力で制御する土殺し、芯出し、円錐、穴あけ、引き上げ、縁押さえ）、`phases_position.py`（前の版の決め打ちの経路）、`timeline.py`（動きの区間とアドミッタンス制御） |
| `src/pottery_hand/evaluation/` | 器を評価する。`metrics.py`（形と失敗の指標）、`bo.py`（探索範囲、目的関数、ガウス過程と点の選択） |
| `configs/` | `full.yaml`（本番の1回分）、`medium.yaml` と `fast.yaml`（開発用の粗い粒子。`fast.yaml` は粗すぎて器が最後までできない）、`bo_*.yaml`（ベイズ最適化の再開）、`final/`（最終の回の設定） |
| `scripts/run/` | 1回分やベイズ最適化の実行、描画、要約と指標の再計算 |
| `third_party/shadow_hand/` | MuJoCo Menagerie の Shadow Hand のモデル（変更なし） |

計算の出力は `out/`、`logs/`、`results/` にでき、リポジトリには含めない。

## ライセンスとクレジット

コードは Apache License 2.0（`LICENSE`）で公開する。
`third_party/shadow_hand/` の Shadow Hand のモデルは MuJoCo Menagerie のもので、元の Apache-2.0 ライセンスのままである。
使ったモデルとライブラリは `THIRD_PARTY.md` にまとめた。
