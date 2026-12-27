# deepstream

[English](README.en.md)

Version **0.1.0**

> **実機未検証**: 実機（Arduino Nano 実ボード、実センサー接続）
> での確認は未実施です。検証範囲はホストテスト、Python 学習
> スクリプトの再実行一致、Nano 実コンパイルまでで、推論時間の
> 実測や XOR 以外のタスクでの量子化精度は未保証です。
> 「検証状況」節を必ず読んでください。

学習と推論・実行を明確に分離した強化学習シリーズの最小形。
**マイコンに載せる部分（deep-do）には学習・逆伝播・動的確保を
一切含めない。** 学習は PC 側（deep-study）で行い、int8 量子化
したモデルをヘッダ形式で渡す。deep-do と deep-study は分けず、
この 1 リポジトリに同梱する。

対象タスクのデフォルトは小さな分類/行動選択
（センサー入力の量子化状態 → 行動ID）。サンプルは XOR 分類
（2→4→2）で、特定ロボット課題には固定しない。
**実際に何を学習させるかは未決定**（対象タスクとデータ収集方法は
今後の判断事項）。

Arduino ライブラリとしての基準は Arduino 側（deep-do）で、
`library.properties` の `includes` は `DeepDoStream.h`。
学習側 Python（`deep-study-stream/train_mlp.py`）は同梱物であり、
Arduino ビルドには含まれない（PC で実行する）。

## 構成

| ファイル | 役割 |
| :--- | :--- |
| `src/DeepDoStream.h` | 推論コア（deep-do）。int8 MLP 推論器＋Qテーブル推論器＋量子化ヘルパー。C++11 ヘッダオンリー、Arduino 非依存、C ヘッダのみ |
| `src/DeepDoStreamAvrProgmem.h` | AVR PROGMEM 用リーダ（opt-in）。モデルを Flash に置き RAM 消費 0 で推論 |
| `examples/DeepDoNano/` | Nano 向け最小スケッチ（生成モデル `model_xor.h` 同梱、PROGMEM 配置） |
| `examples/DeepDoNano/model_xor.h` | 生成モデルヘッダ（出典・再生成は下記。手で編集しない） |
| `deep-study-stream/train_mlp.py` | 学習側（deep-study、同梱物）。依存なし純 Python、シード固定で決定的。Arduino ビルド対象外 |
| [`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) | モデル形式 v1 の確定仕様（量子化、ヘッダ/バイナリ両形式、バージョン・形状不一致の扱い） |
| `tests/host_test.cpp` | ホストテスト（手計算一致、量子化境界、生成モデル往復、バイナリ検証、Qテーブル） |
| `tests/invalid_shape.cpp` | 形状不一致がコンパイル時に拒否される確認用 |

接続点の定義（実ライブラリ依存は持ち込まない）:

- 入力: IMUstream 等のセンサー値を `quantize_fixed()` /
  `quantize_q7()` で [-1, 1] 前提の int8 列に量子化して渡す。
- 出力: 行動ID（uint8_t）。Servostream / `servo::` 等へ渡す
  写像は利用側の仕事。
- 重み保存: 既定は生成ヘッダの const 定数（AVR は PROGMEM）。
  ROMstream へ保存したい場合はバイナリ形式＋`load_binary()`。

## モデル形式 v1（要点）

確定仕様は [`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md)。要点:

- 1隠れ層 MLP `In -> Hidden -> Out`（各 1..256、コンパイル時
  定数。int32 累積が溢れない上限）。Qテーブル（状態×行動の
  int16）は別形式で、生成側が固定長配列として出す。
- 入力・隠れ活性は対称 int8（実数 ~= q / 127、範囲 [-1, 1]
  前提、範囲外はクランプ）。重みは層ごと int8
  （スケール = max|W| / 127、学習側が決める。推論側はスケール
  値自体を持たない）。バイアスは累積器ドメインの int32
  （絶対値 2^30 以下）。
- 隠れ層の再量子化は丸め付き右シフト `shift1`（0..24）のみ
  （乗算器なし）。活性化は Identity / ReLU / HardTanh の
  いずれかで隠れ層のみ。出力は int32 ロジットの argmax
  （同点は小さいID優先）。層ごと一様スケールのため
  **スコアの絶対値・確率較正は保証しない**（分類/行動選択専用）。
- 格納形式は2つ。A. C++ ヘッダ形式（既定）: 生成ヘッダの
  `static const` 定数。AVR では include 前に
  `DEEPSTREAM_MODEL_PROGMEM` を定義すると PROGMEM 配置になり
  `ProgmemReader` で RAM 消費 0 で読める。B. バイナリ形式:
  ヘッダ16B＋ペイロード＋CRC-16/CCITT-FALSE（全て
  リトルエンディアン、ROMstream 保存想定）。`load_binary()` が
  検証して RAM 上のモデルへ変換する。
- バージョン違いは移行を試みず `ErrorVersionMismatch` で止まる。
  形状不一致は型で潰せるものはコンパイル時に拒否し、実行時に
  しか分からないものは fail（出力引数は変更しない）。

## 学習手順（deep-study、純 Python）

依存なし純 Python（numpy 不要）。デフォルトのタスクは XOR 分類
（入力2 → 隠れ4 → 出力2、データ4件、入力は [-1, 1] 正規化済み
前提）。float MLP（ReLU＋softmax 交差エントロピー）を全バッチ
勾配降下で学習し、int8 量子化して C++ ヘッダを出力する。
生成ヘッダに時刻等を含めないため、同一シード・同一
ハイパーパラメータで同一出力になる（決定的・再現可能）。

```sh
# リポジトリルートから。既定の出力先は
# examples/DeepDoNano/model_xor.h
python3 deep-study-stream/train_mlp.py
# 同一シードで同一出力 (決定的)。--seed / --epochs / --lr で変更可
python3 deep-study-stream/train_mlp.py --seed 42 --epochs 4000 --lr 0.3
python3 deep-study-stream/train_mlp.py --out /tmp/model.h
```

### 生成モデルヘッダの出典と再生成

- `examples/DeepDoNano/model_xor.h` の出典は
  `deep-study-stream/train_mlp.py` の生成物で、手書きではない。
  ヘッダ冒頭に再生成コマンドと学習記録（シード・損失・精度）が
  記録されている。手で編集しないこと。
- 再生成は上記コマンド（既定値 seed=42、epochs=4000、lr=0.3）。
  再実行すると同梱ヘッダとバイト一致する（ホストテスト
  `tests/run_host_tests.sh` でも再生成一致を毎回確認する）。
- 別タスクに使う場合はスクリプト内のデータセット
  （`DATASET_X` / `DATASET_Y`）と層構成
  （`IN_SIZE` / `HIDDEN_SIZE` / `OUT_SIZE`）を差し替える。
  形式は [`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) に従う。

## 推論側の使い方（deep-do）

```cpp
#include <avr/pgmspace.h>
#define DEEPSTREAM_MODEL_PROGMEM
#include "DeepDoStream.h"
#include "DeepDoStreamAvrProgmem.h"
#include "model_xor.h"  // 生成ヘッダ

deepstream::Mlp<2, 4, 2, deepstream::ProgmemReader> mlp(
    deepstream_generated::kXorModel);

const int8_t input[2] = {
    deepstream::quantize_fixed(accel_x_raw, 16384),  // 例: ±2g 生値
    deepstream::quantize_fixed(gyro_z_raw, 131 * 250)};
uint8_t action = 0;
if (mlp.infer(input, action)) {
    // action をサーボ指令等へ写像する (利用側)
} else {
    // mlp.last_error(): BadModel / VersionMismatch 等。sticky
    mlp.clear();
}
```

## API 要点

- `Mlp<In, Hidden, Out, Reader=RamReader>`: 層サイズは
  コンパイル時定数。`infer(input, action)` /
  `infer_scores(input, scores)`（int32 ロジット）。
  入力長は型で固定され、形状不一致はコンパイル時に拒否。
  実行時長さ版 `infer(ptr, len, action)` は不一致で
  `fail`（`ErrorShapeMismatch`）。
- 累積は int32、再量子化は丸め付き右シフトのみ（整数演算のみ）。
  float 経路は `quantize_q7()` / `dequantize_q7()` の opt-in で、
  呼ばなければ float コードは乗らない。
- `QTable<StateCount, ActionCount, Reader>`: int16 Q値の
  argmax 行動選択。同点は小さい行動ID優先（決定的）。
  状態ID範囲外は `fail`（`ErrorOutOfRange`）。
  **Q値の学習・更新はしない**（読み出し専用）。
- `argmax(scores)`: 同点は小さいインデックス優先。
- `load_binary(model, data, len)`: バイナリ形式の検証・読み込み。
  失敗時は出力先を変更しない。
- 状態語彙は他 Stream と統一: `good` / `fail`、sticky、
  `clear()` は状態のみリセット。失敗時は出力引数不変。

## やらないこと（正直に）

- 本格的な強化学習環境（環境接続・経験蓄積・報酬設計）、
  GPU 学習、自動微分フレームワーク、オンライン学習
  （マイコン上での重み/Q値更新）。
- 多層（隠れ層2つ以上）、畳み込み、再帰、per-channel 量子化、
  スコアの確率較正。形式バージョンを上げて将来拡張する
  （[`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md)）。
- 学習データの収集手段そのもの。センサーログの取得・
  ラベル付けは利用側（WiFistream / BLEstream / ROMstream 等）の
  組み合わせで、deepstream は形式と推論器までを担う。

## 検証状況（層を分けて記録）

- ①ホスト C++: **102 checks 全通過**
  （手計算一致、再量子化シフトの丸め、飽和 -128/127、
  量子化クランプ、argmax 同点、Qテーブル選択と範囲外、
  不正モデルの fail/sticky、生成 XOR モデルの分類 4/4 と
  Python 側ロジット完全一致、バイナリ往復・破損・
  バージョン違い・形状不一致）。
  `g++ -std=c++11 -Wall -Wextra -Werror`、ASan+UBSan も全通過。
  形状不一致のコンパイル失敗も確認済み。
- ①Python 学習: seed=42、4000 epochs、lr=0.3 で
  損失 0.916519 → **0.000109**、float 精度 1.000、
  **量子化後精度 1.000（学習データ4件中4件）**。
  再実行し生成ヘッダが同梱物とバイト一致（決定的）を確認。
- ②実コンパイル: Arduino Nano（`arduino:avr:nano`、AVR コア
  1.8.8）で生成モデル込み最小スケッチ
  [`examples/DeepDoNano/`](examples/DeepDoNano/) が成功。
  **Flash 4,090 B / 30,720 B、RAM 303 B / 2,048 B**
  （Serial 出力込み。モデルは PROGMEM 配置で RAM に
  乗っていない）。
- ③実機: **未実施**。

### 実機確認の要点（実施時）

1. Nano へ書き込み、シリアルに `model ok` と
   XOR 4パターンの行動ID（0,1,1,0 の順）が1秒ごとに出ること。
2. IMUstream と接続し、実センサー値を量子化して入力した場合に
   行動IDが姿勢変化へ追随すること（対象タスク確定後）。
3. 推論周期が制御ループ（サーボ更新等）を圧迫しないこと
   （`micros()` で `infer()` の所要時間を測る）。

## 未決定事項

1. **対象タスク**: 何を学習させるか（例: 姿勢分類、障害物回避の
   行動選択、ライントレースの状態分類）。データ収集方法も含む。
2. 学習側の将来形: 純 Python のまま拡張するか、
   numpy 等の依存を許すか。

## ライセンス

[LICENSE](LICENSE)（Low Copyright Custom License v2.4）を参照。
日本語が優先言語です。学習側 Python と生成モデルヘッダも
同梱物として同じライセンスに従います。

## 開発内部資料について

開発側リポジトリ専用で、公開側には含めません。
[`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) はモデル形式の
公開仕様であり、内部資料ではありません。
