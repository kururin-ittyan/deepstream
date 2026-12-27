# Changelog

## 0.1.0 (2026-12-27) — 初期開発版

- Stream シリーズ統括リポジトリのプロトタイプから切り出した
  初期開発版。deep-do（推論・実行、Arduino 側）と deep-study
  （学習、PC 側純 Python）は分けず 1 リポジトリに同梱。
  `library.properties` は Arduino 側（deep-do）基準で、学習側
  Python は同梱物（Arduino ビルド対象外）。
- モデル形式 v1（1隠れ層 MLP、対称 int8、再量子化は丸め付き
  右シフトのみ、ヘッダ/バイナリ両形式）、Qテーブル行動選択、
  AVR PROGMEM リーダ（opt-in）を含む。生成モデルヘッダは
  `examples/DeepDoNano/model_xor.h`（`train_mlp.py` 生成物、
  再実行でバイト一致）。
- バージョン文字列を `0.1.0` に統一（`DEEPSTREAM_VERSION`、
  `library.properties`、README 日英）。モデル形式バージョン
  （v1）はライブラリバージョンとは別。
- 実機未検証。対象タスクとデータ収集方法は未決定。
- 検証: ホスト 102 checks＋ASan/UBSan 全通過、Python 学習
  再実行で生成ヘッダ一致、Nano 実コンパイル
  Flash 4,090 B / RAM 303 B。
