// DeepDoStreamAvrProgmem.h - AVR PROGMEM 用リーダ (opt-in)
// モデル/Qテーブルを PROGMEM (Flash) に置き、RAM を消費せずに
// 推論するための Reader 実装。コア (DeepDoStream.h) は通常
// メモリ前提で、AVR 固有の読み出しはこのヘッダに隔離する。
//
// 使い方:
//   #include <avr/pgmspace.h>
//   #define DEEPSTREAM_MODEL_PROGMEM
//   #include "DeepDoStream.h"
//   #include "DeepDoStreamAvrProgmem.h"
//   #include "model_xor.h"  // 生成ヘッダ (PROGMEM 配置になる)
//   deepstream::Mlp<2, 4, 2, deepstream::ProgmemReader>
//       mlp(deepstream_generated::kXorModel);
#ifndef DEEPDOSTREAM_AVR_PROGMEM_H
#define DEEPDOSTREAM_AVR_PROGMEM_H

#include <avr/pgmspace.h>
#include <stdint.h>

#include "DeepDoStream.h"

namespace deepstream {

struct ProgmemReader {
    static uint8_t read_u8(const uint8_t *p) {
        return pgm_read_byte(p);
    }
    static uint16_t read_u16(const uint16_t *p) {
        return pgm_read_word(p);
    }
    static int8_t read_i8(const int8_t *p) {
        return (int8_t)pgm_read_byte(p);
    }
    static int16_t read_i16(const int16_t *p) {
        return (int16_t)pgm_read_word(p);
    }
    static int32_t read_i32(const int32_t *p) {
        return (int32_t)pgm_read_dword(p);
    }
};

}  // namespace deepstream

#endif  // DEEPDOSTREAM_AVR_PROGMEM_H
