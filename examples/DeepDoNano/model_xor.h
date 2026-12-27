// 生成ファイル: deep-study-stream/train_mlp.py が出力。手で編集しない。
// 再生成: python3 train_mlp.py --seed 42 --epochs 4000 --lr 0.3
// 学習記録: task=XOR in=2 hidden=4 out=2
//   float 最終損失=0.000109 精度=1.000 /
//   量子化後精度=1.000 (学習データ 4 件に対する一致率)
// 形式: docs/MODEL_FORMAT.md (リポジトリルート基準)
// 使い方: DeepDoStream.h を先に include してから本ヘッダを読む。
// AVR で PROGMEM に置く場合は include 前に
//   #define DEEPSTREAM_MODEL_PROGMEM
//   #include <avr/pgmspace.h>
// とし、deepstream::ProgmemReader を使う (DeepDoStreamAvrProgmem.h)。
#ifndef DEEPSTREAM_GENERATED_MODEL_XOR_H
#define DEEPSTREAM_GENERATED_MODEL_XOR_H

#include <stdint.h>

#ifndef DEEPSTREAM_MODEL_ATTR
#if defined(DEEPSTREAM_MODEL_PROGMEM)
#define DEEPSTREAM_MODEL_ATTR PROGMEM
#else
#define DEEPSTREAM_MODEL_ATTR
#endif
#endif

namespace deepstream_generated {

static const deepstream::MlpModel<2, 4, 2>
    kXorModel DEEPSTREAM_MODEL_ATTR = {
        0x4453, 1, 1, 8, 0,
        {  // w1 [hidden][in]
        95, -95, -92, 101, -127, -127, 115, 115
        },
        {  // b1 (累積器ドメイン int32)
        0, 1185, 0, 0
        },
        {  // w2 [out][hidden]
        -85, -84, 92, 127, 107, 95, -117, -120
        },
        {  // b2 (累積器ドメイン int32)
        -1891, 1891
        },
};

// 同一モデルのバイナリ形式 (ROMstream 保存想定)。
// deepstream::load_binary() で検証・読み込みできる。
static const uint8_t kXorModelBinary[] DEEPSTREAM_MODEL_ATTR = {
        83, 68, 1, 1, 8, 0, 2, 0, 4, 0, 2, 0,
        40, 0, 0, 0, 95, 161, 164, 101, 129, 129, 115, 115,
        0, 0, 0, 0, 161, 4, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 171, 172, 92, 127, 107, 95, 139, 136,
        157, 248, 255, 255, 99, 7, 0, 0, 140, 205
};
static const uint16_t kXorModelBinarySize =
    (uint16_t)sizeof(kXorModelBinary);

}  // namespace deepstream_generated

#endif  // DEEPSTREAM_GENERATED_MODEL_XOR_H
