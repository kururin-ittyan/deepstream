// DeepDoStream ホストテスト
// ビルド: g++ -std=c++11 -Wall -Wextra -Werror -I../src host_test.cpp
#include <stdio.h>
#include <string.h>

#include "DeepDoStream.h"
#include "../examples/DeepDoNano/model_xor.h"

static int checks = 0;
static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        ++checks;                                                       \
        if (!(cond)) {                                                  \
            ++failures;                                                 \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
        }                                                               \
    } while (0)

using namespace deepstream;

// 手計算用モデル: In=2, Hidden=2, Out=2, ReLU, shift1=7
// w1 = [[127,0],[0,127]], b1 = [0,0]
// w2 = [[127,0],[0,127]], b2 = [0,1000]
// 入力 [127,-127]: acc1 = [16129, -16129]
//   再量子化 (丸め付き >>7): [126, -126] -> ReLU [126, 0]
//   scores = [126*127, 0*127+1000] = [16002, 1000], action 0
static MlpModel<2, 2, 2> make_hand_model() {
    MlpModel<2, 2, 2> m;
    memset(&m, 0, sizeof(m));
    m.magic = kModelMagic;
    m.version = kModelVersion;
    m.activation = ActivationRelu;
    m.shift1 = 7;
    m.w1[0] = 127; m.w1[1] = 0;
    m.w1[2] = 0;   m.w1[3] = 127;
    m.b1[0] = 0;   m.b1[1] = 0;
    m.w2[0] = 127; m.w2[1] = 0;
    m.w2[2] = 0;   m.w2[3] = 127;
    m.b2[0] = 0;   m.b2[1] = 1000;
    return m;
}

static void test_hand_calc() {
    MlpModel<2, 2, 2> model = make_hand_model();
    Mlp<2, 2, 2> mlp(model);
    const int8_t in[2] = {127, -127};
    int32_t scores[2] = {-1, -1};
    CHECK(mlp.infer_scores(in, scores));
    CHECK(scores[0] == 16002);
    CHECK(scores[1] == 1000);
    uint8_t action = 99;
    CHECK(mlp.infer(in, action));
    CHECK(action == 0);
    CHECK(mlp.good());

    // -128 入力も処理できる (対称量子化では出ないが回り込まない)
    const int8_t in_min[2] = {-128, 127};
    CHECK(mlp.infer_scores(in_min, scores));
    // acc1 = [-16256, 16129] -> [-127, 126] -> ReLU [0, 126]
    CHECK(scores[0] == 0);
    CHECK(scores[1] == 126 * 127 + 1000);
}

static void test_requant_and_saturation() {
    // 丸め付き右シフト (白箱)。Python 側と同一の floor 意味論
    CHECK(detail::requant_shift(3, 1) == 2);
    CHECK(detail::requant_shift(2, 1) == 1);
    CHECK(detail::requant_shift(1, 1) == 1);   // 0.5 は切り上げ
    CHECK(detail::requant_shift(0, 1) == 0);
    CHECK(detail::requant_shift(-1, 1) == 0);  // -0.5 は +inf 側へ
    CHECK(detail::requant_shift(-2, 1) == -1);
    CHECK(detail::requant_shift(-3, 1) == -1);
    CHECK(detail::requant_shift(12345, 0) == 12345);
    CHECK(detail::requant_shift(-12345, 0) == -12345);

    // 飽和: shift=0 で大きな acc が 127 / -128 にクランプされる
    MlpModel<2, 2, 2> model = make_hand_model();
    model.shift1 = 0;
    model.w1[0] = 127; model.w1[1] = 127;
    model.w1[2] = -127; model.w1[3] = -127;
    model.activation = ActivationIdentity;
    Mlp<2, 2, 2> mlp(model);
    const int8_t in[2] = {127, 127};
    int32_t scores[2];
    CHECK(mlp.infer_scores(in, scores));
    // hidden = [clamp(32258)=127, clamp(-32258)=-128]
    CHECK(scores[0] == 127 * 127);
    CHECK(scores[1] == -128 * 127 + 1000);

    // HardTanh も飽和線形として同じクランプ
    model.activation = ActivationHardTanh;
    Mlp<2, 2, 2> mlp2(model);
    CHECK(mlp2.infer_scores(in, scores));
    CHECK(scores[0] == 127 * 127);
    CHECK(scores[1] == -128 * 127 + 1000);
}

static void test_quantize_helpers() {
    CHECK(quantize_q7(1.0f) == 127);
    CHECK(quantize_q7(-1.0f) == -127);
    CHECK(quantize_q7(2.5f) == 127);    // クランプ
    CHECK(quantize_q7(-2.5f) == -127);  // クランプ
    CHECK(quantize_q7(0.0f) == 0);
    CHECK(quantize_q7(0.5f) == 64);
    CHECK(quantize_q7(-0.5f) == -64);

    CHECK(quantize_fixed(1000, 1000) == 127);
    CHECK(quantize_fixed(-1000, 1000) == -127);
    CHECK(quantize_fixed(2000, 1000) == 127);
    CHECK(quantize_fixed(-2000, 1000) == -127);
    CHECK(quantize_fixed(500, 1000) == 64);
    CHECK(quantize_fixed(-500, 1000) == -64);
    CHECK(quantize_fixed(0, 1000) == 0);
    CHECK(quantize_fixed(1, 3) == 42);
}

static void test_argmax_tie() {
    const int32_t a[3] = {5, 5, 3};
    const int32_t b[3] = {1, 9, 9};
    const int32_t c[3] = {-7, -7, -7};
    CHECK(argmax(a) == 0);
    CHECK(argmax(b) == 1);
    CHECK(argmax(c) == 0);
}

static void test_bad_model_and_sticky() {
    const int8_t in[2] = {10, 20};
    uint8_t action = 77;

    MlpModel<2, 2, 2> model = make_hand_model();
    model.magic = 0x1234;
    Mlp<2, 2, 2> mlp(model);
    CHECK(!mlp.infer(in, action));
    CHECK(action == 77);  // 失敗時は出力不変
    CHECK(mlp.fail());
    CHECK(mlp.last_error() == ErrorBadModel);
    // sticky: 直しても clear() するまで失敗し続ける
    model.magic = kModelMagic;
    CHECK(!mlp.infer(in, action));
    mlp.clear();
    CHECK(mlp.good());
    CHECK(mlp.infer(in, action));

    model.version = 99;
    Mlp<2, 2, 2> mlp_v(model);
    CHECK(!mlp_v.validate());
    CHECK(mlp_v.last_error() == ErrorVersionMismatch);

    model = make_hand_model();
    model.activation = 9;
    Mlp<2, 2, 2> mlp_a(model);
    CHECK(!mlp_a.validate());
    CHECK(mlp_a.last_error() == ErrorBadModel);

    model = make_hand_model();
    model.shift1 = 25;
    Mlp<2, 2, 2> mlp_s(model);
    CHECK(!mlp_s.validate());
    CHECK(mlp_s.last_error() == ErrorBadModel);

    model = make_hand_model();
    model.b1[0] = (1 << 30) + 1;
    Mlp<2, 2, 2> mlp_b(model);
    CHECK(!mlp_b.validate());
    CHECK(mlp_b.last_error() == ErrorBadModel);

    // 実行時長さ版の形状不一致
    model = make_hand_model();
    Mlp<2, 2, 2> mlp_len(model);
    const int8_t in3[3] = {1, 2, 3};
    action = 77;
    CHECK(!mlp_len.infer(in3, 3, action));
    CHECK(action == 77);
    CHECK(mlp_len.last_error() == ErrorShapeMismatch);
    mlp_len.clear();
    CHECK(mlp_len.infer(in3, 2, action));
}

static void test_qtable() {
    // [state][action]、同点・負値を含む
    static const int16_t q[3 * 3] = {
        10, 10, 3,     // 同点 -> action 0
        -5, 0, -1,     // -> action 1
        100, 200, 200  // 同点 -> action 1
    };
    QTable<3, 3> table(q);
    uint8_t action = 99;
    int16_t value = -999;
    CHECK(table.action(0, action, value));
    CHECK(action == 0 && value == 10);
    CHECK(table.action(1, action, value));
    CHECK(action == 1 && value == 0);
    CHECK(table.action(2, action, value));
    CHECK(action == 1 && value == 200);

    // 範囲外: fail + 出力不変 + sticky
    action = 99;
    value = -999;
    CHECK(!table.action(3, action, value));
    CHECK(action == 99 && value == -999);
    CHECK(table.fail());
    CHECK(table.last_error() == ErrorOutOfRange);
    CHECK(!table.action(0, action, value));
    table.clear();
    CHECK(table.action(0, action));
    CHECK(action == 0);
}

static void test_generated_model_roundtrip() {
    // deep-study-stream 生成モデル (XOR 2-4-2)。
    // 学習データ4件に対する一致率 4/4 を、Python 側と同一の
    // ロジット値まで含めて検証する (学習->量子化->推論の往復)。
    Mlp<2, 4, 2> mlp(deepstream_generated::kXorModel);
    static const float xs[4][2] = {
        {-1.0f, -1.0f}, {-1.0f, 1.0f}, {1.0f, -1.0f}, {1.0f, 1.0f}};
    static const uint8_t labels[4] = {0, 1, 1, 0};
    static const int32_t expected_logits[4][2] = {
        {9701, -12851}, {-10291, 11391},
        {-9881, 11949}, {11831, -10934}};
    int correct = 0;
    for (int n = 0; n < 4; ++n) {
        const int8_t in[2] = {quantize_q7(xs[n][0]),
                              quantize_q7(xs[n][1])};
        int32_t scores[2];
        CHECK(mlp.infer_scores(in, scores));
        CHECK(scores[0] == expected_logits[n][0]);
        CHECK(scores[1] == expected_logits[n][1]);
        uint8_t action = 99;
        CHECK(mlp.infer(in, action));
        if (action == labels[n]) ++correct;
    }
    CHECK(correct == 4);
    printf("generated XOR model accuracy: %d/4 on training data\n",
           correct);
}

static void test_binary_format() {
    CHECK((binary_size<2, 4, 2>() ==
           deepstream_generated::kXorModelBinarySize));

    MlpModel<2, 4, 2> loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(load_binary(loaded, deepstream_generated::kXorModelBinary,
                      deepstream_generated::kXorModelBinarySize) ==
          ErrorNone);
    Mlp<2, 4, 2> mlp(loaded);
    const int8_t in[2] = {-127, 127};
    uint8_t action = 99;
    CHECK(mlp.infer(in, action));
    CHECK(action == 1);

    // 破損 (ペイロード1バイト反転) -> CRC 不一致で Corrupt、out 不変
    uint8_t buf[128];
    const size_t len = deepstream_generated::kXorModelBinarySize;
    memcpy(buf, deepstream_generated::kXorModelBinary, len);
    buf[20] ^= 0xFF;
    MlpModel<2, 4, 2> sentinel;
    memset(&sentinel, 0x5A, sizeof(sentinel));
    CHECK(load_binary(sentinel, buf, len) == ErrorCorrupt);
    CHECK(sentinel.magic == 0x5A5A);

    // バージョン違い -> VersionMismatch (CRC より先に判定)
    memcpy(buf, deepstream_generated::kXorModelBinary, len);
    buf[2] = 99;
    CHECK(load_binary(sentinel, buf, len) == ErrorVersionMismatch);
    CHECK(sentinel.magic == 0x5A5A);

    // 形状不一致 (Hidden=5 で読もうとする) -> ShapeMismatch
    MlpModel<2, 5, 2> wrong_shape;
    CHECK(load_binary(wrong_shape,
                      deepstream_generated::kXorModelBinary, len) ==
          ErrorShapeMismatch);

    // 切り詰め -> Corrupt
    CHECK(load_binary(sentinel, deepstream_generated::kXorModelBinary,
                      len - 1) == ErrorCorrupt);
    CHECK(load_binary(sentinel, NULL, 0) == ErrorCorrupt);
}

int main() {
    test_hand_calc();
    test_requant_and_saturation();
    test_quantize_helpers();
    test_argmax_tie();
    test_bad_model_and_sticky();
    test_qtable();
    test_generated_model_roundtrip();
    test_binary_format();
    printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
