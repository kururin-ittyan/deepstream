// DeepDoStream.h - deepstream 0.1.0 (deep-do: 推論・実行側)
// deepstream の実行側 (deep-do-stream)。学習済みモデルの推論・
// 行動選択だけを行い、学習・逆伝播・動的確保は一切含まない。
// C++11 ヘッダオンリー。Arduino / 特定ライブラリ非依存。
// 6原則: Low RAM / Low CPU / High Speed / High Quality /
//        Low Storage / Very Useful
//
// 位置付け: ドメイン層。入力は
// IMUstream 等のセンサー値を量子化した int8 列、出力は行動ID
// (Servostream / servo:: 等へ渡す想定) だが、接続点は型の
// 受け渡しだけで、実ライブラリへの依存は持ち込まない。
// モデル形式は docs/MODEL_FORMAT.md。
//
// 量子化方式:
//   - 入力/隠れ活性は対称 int8 (実数 ~= q / 127、[-1, 1] 前提)
//   - 重みは層ごとに int8、バイアスは累積器ドメインの int32
//   - 累積は int32、隠れ層の再量子化は丸め付き右シフトのみ
//     (整数演算のみ。float 経路は quantize_q7() 等の opt-in で、
//     呼ばなければ float コードは乗らない)
//   - 出力は int32 ロジットの argmax (同点は小さいID優先で決定的)。
//     層ごと一様スケールなのでスコアの絶対値・確率較正は
//     保証しない。分類/行動選択専用と割り切る。
//
// 重みの置き場所:
//   - コアは通常メモリ前提 (RamReader)。モデルは const 固定長
//     配列なので、Flash に置けるボードではそのまま Flash 定数、
//     AVR では PROGMEM + ProgmemReader (DeepDoStreamAvrProgmem.h、
//     opt-in) で RAM を消費しない。
//   - ROMstream 等に保存したバイナリ形式は load_binary() で
//     検証して RAM 上のモデルへ読み込む (その分 RAM を使う)。
//
// 状態語彙は他 Stream と統一: good / fail、sticky、
// clear() は状態のみリセット。形状不一致はコンパイル時に
// 潰せるものは static_assert / 型で拒否し、バイナリ経由など
// 実行時にしか分からないものは fail + last_error() で示す。
#ifndef DEEPDOSTREAM_H
#define DEEPDOSTREAM_H

// AVR の avr-gcc には C++ 標準ヘッダが無いため C ヘッダを使う
#include <stddef.h>
#include <stdint.h>

#define DEEPSTREAM_VERSION "0.1.0"
#define DEEPDOSTREAM_VERSION DEEPSTREAM_VERSION

namespace deepstream {

// モデル形式の定数 (docs/MODEL_FORMAT.md)
static const uint16_t kModelMagic = 0x4453;  // 'D', 'S'
static const uint8_t kModelVersion = 1;
static const uint8_t kBinaryHeaderSize = 16;

enum Activation {
    ActivationIdentity = 0,
    ActivationRelu = 1,
    ActivationHardTanh = 2  // 飽和線形 (clamp そのもの)
};

enum Error {
    ErrorNone = 0,
    ErrorBadModel,         // マジック不一致・活性化種別不正・値域外
    ErrorVersionMismatch,  // 形式バージョン違い (移行は試みない)
    ErrorShapeMismatch,    // 層形状がテンプレート引数と不一致
    ErrorCorrupt,          // バイナリ長・CRC 不一致
    ErrorOutOfRange        // 実行時引数 (入力長・状態ID) が範囲外
};

// 状態ビット (他 Stream と共通の語彙。推論専用なので eof は無い)
enum StateBits {
    goodbit = 0,
    failbit = 1
};

// モデル本体。層サイズはコンパイル時定数で、重みは固定長配列。
// 生成ヘッダ (deep-study-stream) がこの型の const 定数を出す。
// 注意: この struct のメモリ配置はバイナリ形式ではない
// (パディングが入る)。バイナリ形式は MODEL_FORMAT.md の
// バイト列定義に従い、load_binary() で変換する。
template <size_t In, size_t Hidden, size_t Out>
struct MlpModel {
    uint16_t magic;
    uint8_t version;
    uint8_t activation;  // Activation
    uint8_t shift1;      // 隠れ層の再量子化右シフト量 (0..24)
    uint8_t reserved;
    int8_t w1[Hidden * In];    // [hidden][in]
    int32_t b1[Hidden];        // 累積器ドメイン
    int8_t w2[Out * Hidden];   // [out][hidden]
    int32_t b2[Out];           // 累積器ドメイン
};

// 通常メモリ用リーダ (既定)。PROGMEM 版は別ヘッダの
// ProgmemReader が同じ概念を満たす。
struct RamReader {
    static uint8_t read_u8(const uint8_t *p) { return *p; }
    static uint16_t read_u16(const uint16_t *p) { return *p; }
    static int8_t read_i8(const int8_t *p) { return *p; }
    static int16_t read_i16(const int16_t *p) { return *p; }
    static int32_t read_i32(const int32_t *p) { return *p; }
};

namespace detail {

inline int8_t clamp_i8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

// floor((v + 2^(shift-1)) / 2^shift)。負数の右シフトの
// 実装定義に依存しない丸め付き再量子化。
inline int32_t requant_shift(int32_t v, uint8_t shift) {
    if (shift == 0) return v;
    const int32_t r = v + (int32_t)(1u << (shift - 1));
    if (r >= 0) return r >> shift;
    return -(((-r) + (int32_t)((1u << shift) - 1u)) >> shift);
}

inline int8_t apply_activation(int32_t v, uint8_t activation) {
    int32_t q = v;
    if (activation == ActivationRelu && q < 0) q = 0;
    // Identity / HardTanh は clamp のみ (HardTanh は飽和が意味論)
    return clamp_i8(q);
}

// バイアス値域の上限。累積 (最大 In*128*128) と足しても
// int32 を溢れさせないための検証用。
static const int32_t kBiasLimit = 1L << 30;  // AVR の 16 ビット int 対策 

inline uint16_t read_u16le(const uint8_t *p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}
inline uint32_t read_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
inline int32_t read_i32le(const uint8_t *p) {
    return (int32_t)read_u32le(p);
}

}  // namespace detail

// CRC-16/CCITT-FALSE (ROMstream と同一方式)。バイナリ形式の
// 末尾2バイト検証用。テーブルなし。
inline uint16_t crc16_ccitt_false(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc = (uint16_t)(crc ^ ((uint16_t)data[i] << 8));
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021)
                                 : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

// argmax。同点は小さいインデックス優先 (決定的タイブレーク)。
template <size_t N>
inline size_t argmax(const int32_t (&scores)[N]) {
    static_assert(N > 0, "argmax needs at least one score");
    size_t best = 0;
    for (size_t i = 1; i < N; ++i) {
        if (scores[i] > scores[best]) best = i;
    }
    return best;
}

// ---- 入力量子化ヘルパー ----
// 物理量 -> int8 (対称、実数 ~= q / 127)。範囲外はクランプし、
// 黙って回り込まない (飽和)。-1.0 は -127 になる (-128 は
// 対称量子化では使わない側。ただし推論入力として -128 が
// 来ても正しく処理される)。

// 整数版: value / full_scale を [-1, 1] とみなす。
// 前提: full_scale > 0。float を使わない。
inline int8_t quantize_fixed(int32_t value, int32_t full_scale) {
    // round(value * 127 / full_scale) を int64 で計算してクランプ
    int64_t num = (int64_t)value * 127;
    int64_t q;
    if (num >= 0) {
        q = (num + full_scale / 2) / full_scale;
    } else {
        q = -((-num + full_scale / 2) / full_scale);
    }
    if (q > 127) return 127;
    if (q < -127) return -127;
    return (int8_t)q;
}

// float 版 (opt-in。呼ばなければ float コードは乗らない)。
inline int8_t quantize_q7(float x) {
    if (x >= 1.0f) return 127;
    if (x <= -1.0f) return -127;
    const float scaled = x * 127.0f;
    return (int8_t)(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
}

inline float dequantize_q7(int8_t q) { return (float)q / 127.0f; }

// ---- MLP 推論器 ----
// In / Hidden / Out はコンパイル時定数。入力配列の長さは型で
// 固定されるため、形状不一致はコンパイル時に拒否される。
// 隠れ活性はスタック上の固定長配列 (Hidden バイト) に置く。
template <size_t In, size_t Hidden, size_t Out,
          typename Reader = RamReader>
class Mlp {
    static_assert(In > 0 && Hidden > 0 && Out > 0,
                  "layer sizes must be positive");
    static_assert(In <= 256 && Hidden <= 256 && Out <= 256,
                  "layer sizes are capped so int32 accumulation "
                  "cannot overflow");

public:
    typedef MlpModel<In, Hidden, Out> Model;

    explicit Mlp(const Model &model)
        : model_(&model), state_(goodbit), last_error_(ErrorNone) {}

    bool good() const { return state_ == goodbit; }
    bool fail() const { return (state_ & failbit) != 0; }
    explicit operator bool() const { return good(); }
    Error last_error() const { return last_error_; }

    // 状態のみリセット (モデルは不変)。
    void clear() {
        state_ = goodbit;
        last_error_ = ErrorNone;
    }

    // モデルヘッダの検証。推論前に1回呼ぶ想定だが、infer() も
    // 内部で検証する (検証済みフラグは持たない。ヘッダ照合は
    // 数バイトの読み出しのみで安いため)。
    bool validate() {
        if (fail()) return false;
        return check_model();
    }

    // ロジット (int32) を計算する。失敗時は out を変更しない。
    bool infer_scores(const int8_t (&input)[In],
                      int32_t (&out)[Out]) {
        if (fail()) return false;
        if (!check_model()) return false;

        int8_t hidden[Hidden];
        const uint8_t shift = Reader::read_u8(&model_->shift1);
        const uint8_t activation = Reader::read_u8(&model_->activation);
        for (size_t j = 0; j < Hidden; ++j) {
            int32_t acc = Reader::read_i32(&model_->b1[j]);
            for (size_t i = 0; i < In; ++i) {
                acc += (int32_t)input[i] *
                       (int32_t)Reader::read_i8(&model_->w1[j * In + i]);
            }
            hidden[j] = detail::apply_activation(
                detail::requant_shift(acc, shift), activation);
        }
        int32_t scores[Out];
        for (size_t k = 0; k < Out; ++k) {
            int32_t acc = Reader::read_i32(&model_->b2[k]);
            for (size_t j = 0; j < Hidden; ++j) {
                acc += (int32_t)hidden[j] *
                       (int32_t)Reader::read_i8(
                           &model_->w2[k * Hidden + j]);
            }
            scores[k] = acc;
        }
        for (size_t k = 0; k < Out; ++k) out[k] = scores[k];
        return true;
    }

    // 行動ID (argmax) を返す。失敗時は action を変更しない。
    bool infer(const int8_t (&input)[In], uint8_t &action) {
        int32_t scores[Out];
        if (!infer_scores(input, scores)) return false;
        action = (uint8_t)argmax(scores);
        return true;
    }

    // 実行時長さ版 (ストリーム/バッファ連携用)。長さ不一致は
    // fail (ErrorShapeMismatch) で、入力には触れない。
    bool infer(const int8_t *input, size_t input_len, uint8_t &action) {
        if (fail()) return false;
        if (input == NULL || input_len != In) {
            set_fail(ErrorShapeMismatch);
            return false;
        }
        int8_t buf[In];
        for (size_t i = 0; i < In; ++i) buf[i] = input[i];
        return infer(buf, action);
    }

private:
    void set_fail(Error e) {
        state_ = (uint8_t)(state_ | failbit);
        last_error_ = e;
    }

    bool check_model() {
        if (Reader::read_u16(&model_->magic) != kModelMagic) {
            set_fail(ErrorBadModel);
            return false;
        }
        if (Reader::read_u8(&model_->version) != kModelVersion) {
            set_fail(ErrorVersionMismatch);
            return false;
        }
        const uint8_t activation = Reader::read_u8(&model_->activation);
        if (activation > ActivationHardTanh) {
            set_fail(ErrorBadModel);
            return false;
        }
        if (Reader::read_u8(&model_->shift1) > 24) {
            set_fail(ErrorBadModel);
            return false;
        }
        for (size_t j = 0; j < Hidden; ++j) {
            const int32_t b = Reader::read_i32(&model_->b1[j]);
            if (b > detail::kBiasLimit || b < -detail::kBiasLimit) {
                set_fail(ErrorBadModel);
                return false;
            }
        }
        for (size_t k = 0; k < Out; ++k) {
            const int32_t b = Reader::read_i32(&model_->b2[k]);
            if (b > detail::kBiasLimit || b < -detail::kBiasLimit) {
                set_fail(ErrorBadModel);
                return false;
            }
        }
        return true;
    }

    const Model *model_;
    uint8_t state_;
    Error last_error_;
};

// ---- バイナリ形式 (ROMstream 保存想定) ----
// レイアウトは docs/MODEL_FORMAT.md。ヘッダ16バイト +
// ペイロード (w1, b1, w2, b2) + CRC-16 2バイト。
template <size_t In, size_t Hidden, size_t Out>
inline size_t binary_size() {
    return kBinaryHeaderSize + Hidden * In + Hidden * 4 +
           Out * Hidden + Out * 4 + 2;
}

// バイナリを検証して RAM 上のモデルへ読み込む。
// 形状がテンプレート引数と違う場合は ErrorShapeMismatch、
// バージョン違いは ErrorVersionMismatch、長さ/CRC 不一致は
// ErrorCorrupt を返し、out は変更しない (全検証後にコピー)。
// 戻り値が ErrorNone のときだけ out が有効。
template <size_t In, size_t Hidden, size_t Out>
inline Error load_binary(MlpModel<In, Hidden, Out> &out,
                         const uint8_t *data, size_t len) {
    if (data == NULL || len < (size_t)kBinaryHeaderSize + 2) {
        return ErrorCorrupt;
    }
    if (detail::read_u16le(data) != kModelMagic) return ErrorBadModel;
    if (data[2] != kModelVersion) return ErrorVersionMismatch;
    const uint8_t activation = data[3];
    const uint8_t shift1 = data[4];
    if (activation > ActivationHardTanh || shift1 > 24) {
        return ErrorBadModel;
    }
    if (detail::read_u16le(data + 6) != In ||
        detail::read_u16le(data + 8) != Hidden ||
        detail::read_u16le(data + 10) != Out) {
        return ErrorShapeMismatch;
    }
    const uint32_t payload_len = detail::read_u32le(data + 12);
    const size_t expected_payload =
        Hidden * In + Hidden * 4 + Out * Hidden + Out * 4;
    if (payload_len != expected_payload ||
        len != (size_t)kBinaryHeaderSize + payload_len + 2) {
        return ErrorCorrupt;
    }
    const uint16_t stored_crc =
        detail::read_u16le(data + kBinaryHeaderSize + payload_len);
    if (crc16_ccitt_false(data, kBinaryHeaderSize + payload_len) !=
        stored_crc) {
        return ErrorCorrupt;
    }

    // バイアス値域もコピー前に検証する (失敗時に out 不変のため)
    {
        const uint8_t *bp = data + kBinaryHeaderSize + Hidden * In;
        for (size_t j = 0; j < Hidden; ++j, bp += 4) {
            const int32_t b = detail::read_i32le(bp);
            if (b > detail::kBiasLimit || b < -detail::kBiasLimit) {
                return ErrorBadModel;
            }
        }
        bp += Out * Hidden;
        for (size_t k = 0; k < Out; ++k, bp += 4) {
            const int32_t b = detail::read_i32le(bp);
            if (b > detail::kBiasLimit || b < -detail::kBiasLimit) {
                return ErrorBadModel;
            }
        }
    }

    const uint8_t *p = data + kBinaryHeaderSize;
    out.magic = kModelMagic;
    out.version = kModelVersion;
    out.activation = activation;
    out.shift1 = shift1;
    out.reserved = 0;
    for (size_t i = 0; i < Hidden * In; ++i) {
        out.w1[i] = (int8_t)*p++;
    }
    for (size_t j = 0; j < Hidden; ++j) {
        out.b1[j] = detail::read_i32le(p);
        p += 4;
    }
    for (size_t i = 0; i < Out * Hidden; ++i) {
        out.w2[i] = (int8_t)*p++;
    }
    for (size_t k = 0; k < Out; ++k) {
        out.b2[k] = detail::read_i32le(p);
        p += 4;
    }
    return ErrorNone;
}

// ---- Qテーブル推論器 ----
// 状態×行動の int16 Q値を引いて argmax で行動を選ぶ。
// Q値の学習・更新はマイコン側では行わない (deep-study-stream が
// テーブルを生成し、ここは読み出し専用)。
template <size_t StateCount, size_t ActionCount,
          typename Reader = RamReader>
class QTable {
    static_assert(StateCount > 0 && ActionCount > 0,
                  "table sizes must be positive");
    static_assert(ActionCount <= 256, "action id must fit in uint8_t");

public:
    // q は [state][action] の固定長配列へのポインタ
    // (PROGMEM 配置時は ProgmemReader を指定する)。
    explicit QTable(const int16_t *q)
        : q_(q), state_(goodbit), last_error_(ErrorNone) {}

    bool good() const { return state_ == goodbit; }
    bool fail() const { return (state_ & failbit) != 0; }
    explicit operator bool() const { return good(); }
    Error last_error() const { return last_error_; }
    void clear() {
        state_ = goodbit;
        last_error_ = ErrorNone;
    }

    // 行動IDと、その Q値を返す。状態ID範囲外は fail
    // (ErrorOutOfRange) で、出力引数は変更しない。
    // 同点は小さい行動ID優先 (決定的タイブレーク)。
    bool action(size_t state_id, uint8_t &out_action,
                int16_t &out_value) {
        if (fail()) return false;
        if (q_ == NULL || state_id >= StateCount) {
            state_ = (uint8_t)(state_ | failbit);
            last_error_ = ErrorOutOfRange;
            return false;
        }
        const int16_t *row = q_ + state_id * ActionCount;
        size_t best = 0;
        int16_t best_value = read_q(row);
        for (size_t a = 1; a < ActionCount; ++a) {
            const int16_t v = read_q(row + a);
            if (v > best_value) {
                best_value = v;
                best = a;
            }
        }
        out_action = (uint8_t)best;
        out_value = best_value;
        return true;
    }

    bool action(size_t state_id, uint8_t &out_action) {
        int16_t value = 0;
        return action(state_id, out_action, value);
    }

private:
    static int16_t read_q(const int16_t *p) {
        return Reader::read_i16(p);
    }

    const int16_t *q_;
    uint8_t state_;
    Error last_error_;
};

}  // namespace deepstream

#endif  // DEEPDOSTREAM_H
