// DeepDoNano - deepstream (deep-do) 最小スケッチ (Nano、検証層②)
// deep-study-stream 生成モデル (XOR 2-4-2) を PROGMEM に置き、
// ProgmemReader 経由で推論する。RAM 上にモデルを持たない。
// 入力はセンサー生値想定の int16 を quantize_fixed() で int8 化
// する整数経路のみ (float は使わない)。
//
// ビルド例 (リポジトリルートから):
//   arduino-cli compile --fqbn arduino:avr:nano --library .
//     examples/DeepDoNano
// 同梱 model_xor.h は deep-study-stream/train_mlp.py の生成物
// (手で編集しない。再生成手順は README 参照)。
#include <avr/pgmspace.h>
#define DEEPSTREAM_MODEL_PROGMEM
#include "DeepDoStream.h"
#include "DeepDoStreamAvrProgmem.h"
#include "model_xor.h"

static deepstream::Mlp<2, 4, 2, deepstream::ProgmemReader> mlp(
    deepstream_generated::kXorModel);

// Qテーブル例: 状態2 x 行動2。こちらも PROGMEM 配置。
static const int16_t kQTable[2 * 2] PROGMEM = {
    10, -3,  // 状態0 -> 行動0
    -1, 42,  // 状態1 -> 行動1
};
static deepstream::QTable<2, 2, deepstream::ProgmemReader> qtable(
    kQTable);

// XOR 4パターン (センサー生値想定、フルスケール 1000)
static const int16_t kPatterns[4][2] = {
    {-1000, -1000}, {-1000, 1000}, {1000, -1000}, {1000, 1000}};
static uint8_t pattern_index = 0;
static uint32_t last_ms = 0;

void setup() {
    Serial.begin(115200);
    Serial.println(mlp.validate() ? "model ok" : "model NG");
}

void loop() {
    const uint32_t now = millis();
    if (now - last_ms < 1000) return;
    last_ms = now;

    const int8_t input[2] = {
        deepstream::quantize_fixed(kPatterns[pattern_index][0], 1000),
        deepstream::quantize_fixed(kPatterns[pattern_index][1], 1000)};
    uint8_t action = 0;
    if (mlp.infer(input, action)) {
        Serial.print("pattern ");
        Serial.print(pattern_index);
        Serial.print(" -> action ");
        Serial.println(action);
        // 行動IDを Servostream / servo:: 等へ渡すのは利用側の仕事。
        // Qテーブルでも同じ行動選択ができることの確認:
        uint8_t q_action = 0;
        if (qtable.action(action, q_action)) {
            Serial.print("  qtable state=action -> ");
            Serial.println(q_action);
        }
    } else {
        Serial.print("infer fail, error=");
        Serial.println((int)mlp.last_error());
        mlp.clear();
    }
    pattern_index = (uint8_t)((pattern_index + 1) & 3);
}
