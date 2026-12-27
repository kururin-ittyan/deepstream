// 形状不一致がコンパイル時に拒否される確認用
// (コンパイル失敗が正しい)。入力長は型で固定されるため、
// 長さ3の配列を In=2 の推論器へ渡すコードは通らない。
#include "DeepDoStream.h"

static const deepstream::MlpModel<2, 4, 2> kModel = {
    deepstream::kModelMagic, deepstream::kModelVersion,
    deepstream::ActivationRelu, 0, 0,
    {0}, {0}, {0}, {0}};

int main() {
    deepstream::Mlp<2, 4, 2> mlp(kModel);
    const int8_t wrong_len[3] = {1, 2, 3};
    uint8_t action = 0;
    mlp.infer(wrong_len, action);  // ここでコンパイルエラーになる
    return action;
}
