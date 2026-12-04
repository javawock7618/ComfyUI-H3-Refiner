# ComfyUI-H3-Refiner

**MiniMax-H3** 動画の **顔＋両手（Face & Dual-Hand）** を 1 ノードで一括リファインするための ComfyUI カスタムノードです。

> **※ このノードはGeminiで作成しました。**

---

## 主な特徴

- **1 ノード完結のオールインワン構成**：動画読み込み（ドラッグ＆ドロップ／Browse）→ 範囲トリミング（`17k+5` スナップ対応）→ 顔リファイン → 両手リファイン（独立 2 トラック）→ 元動画へのマージまでを単一ノード（`ComfyUIH3Refiner`）で実行します。
- **全フレーム顔スキャン＆ターゲット選択**：トリミング範囲にかかわらず動画全編をスキャンして登場人物を一覧表示し、修正したい人物（`#1`, `#2` ...）だけを指定できます。
- **ターゲット連動ハンドフィルタ**：`#1` などのターゲット顔を指定すると、手パスも自動で同じ人物に連動します。別カットの他人物はスキップし、同一フレームに複数人がいる場合も対象人物側の手だけを優先的に修正します。
- **SAM マスク内蔵**：Ultralytics SAM プリセット（`sam2.1_b.pt` / `sam2.1_s.pt` / `mobile_sam.pt`、初回自動ダウンロード対応）または `ComfyUI/models/sams/` 配下のモデル（`sam_vit_b_01ec64.pth` 等）を外部ノードなしでそのまま利用できます。マスク生成後は自動で CPU 退避して VRAM を解放します。
- **破綻を抑えたスティッチ＆追従**：Savitzky-Golay 平滑化、サイズに応じたフレーム別デノイズ、手の短時間モーションブラー抜けの自動ブリッジ、ソース解像度基準のフェザーと色合わせを組み込んでいます。
- **コンパクト I/O 比較出力（`compare_images`）**：顔・左手・右手のクロップ領域だけを `INPUT | RESULT` で並べた軽量な比較動画を出力します。
- **I/O 折りたたみ＆2 タブ UI**：Nodes 1.0 / Nodes 2.0 両対応の I/O スロット折りたたみボタンと、`Models & Refine` / `Prompts & Sampler` の 2 タブ構成を採用しています。

---

## インストール方法

1. `ComfyUI/custom_nodes/` に `ComfyUI-H3-Refiner` を配置します：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/javawock7618/ComfyUI-H3-Refiner.git
   ```
2. 依存パッケージをインストールします：
   ```bash
   pip install -r ComfyUI-H3-Refiner/requirements.txt
   ```
3. `ComfyUI/models/ultralytics/bbox/` に顔・手検出モデル（例：`face_yolov8m.pt`, `hand_yolov8s.pt`）を配置します。
4. （任意）`ComfyUI/models/sams/` に SAM モデルを配置するか、`SAM Model` を `sam2.1_b.pt`（初回自動ダウンロード）のまま使用します。
5. ComfyUI を再起動し、ブラウザを強制リロード（`Ctrl + F5`）します。

---

## 使い方

1. ノード検索から **`ComfyUI-H3-Refiner`**（`MiniMax H3/Refiner`）を配置し、`model` / `clip` / `vae_video` / `vae_audio`（必要に応じて `face_ref_image`）を接続します。
2. プレビュー枠へ動画をドラッグ＆ドロップするか、**Browse** から選択します。
3. （任意）トリミングバーの左右ハンドルをドラッグ（またはバー上で `Shift + クリック`）して処理範囲を指定します。範囲指定時は **`17k+5`** を ON にするのがおすすめです。
4. （複数人が登場する動画の場合）**Models & Refine** タブの **Scan Faces** を押し、サムネイルから対象人物（`#1`, `#2` ...）を選択します。顔・手ともに選択した人物へ連動します。
5. **Face Denoise**（既定 `0.20`）、**Hand Denoise**（既定 `0.30`）、**Mask Feather**（既定 `6`）、**Steps**（Turbo 構成なら `4`）を必要に応じて調整して実行します。
6. 出力の `images` / `audio` / `fps` を保存・プレビューノードへ接続し、確認用に `compare_images` / `preview` も必要に応じて接続します。

---

## 同梱ワークフロー

- **`workflows/ComfyUI-H3-Refiner.json`**：MiniMax-H3 ローダー、任意の `Face Ref Image`、`ComfyUI-H3-Refiner`、比較プレビュー、`CreateVideo` / `SaveVideo` を接続したサンプルワークフローです。

---

## ライセンス

本プロジェクトは **GNU General Public License v3.0（GPL-3.0）** のもとで公開されています。[LICENSE](LICENSE) および英語版ドキュメント [README.md](README.md) を参照してください。
