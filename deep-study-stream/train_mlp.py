#!/usr/bin/env python3
"""deep-study-stream 学習スクリプト (deepstream 0.1.0 同梱、PC 側)。

PC 側で float MLP を学習し、int8 量子化して deep-do-stream が
直接読める C++ ヘッダを出力する。依存なし純 Python (numpy 不要)。
決定的: 同一シード・同一ハイパーパラメータで同一出力になる
(生成ヘッダに時刻等を含めない)。

対象タスクのデフォルトは XOR 分類 (入力2 -> 隠れ4 -> 出力2)。
センサー入力の量子化状態 -> 行動ID、という形の最小実証であり、
特定ロボット課題には固定しない。データセットと層構成を差し替えれば
同じ流れで別タスクに使える (形式は ../docs/MODEL_FORMAT.md)。

量子化方式 (deep-do-stream と一致させること):
  - 入力/隠れ活性は対称 int8 (実数 ~= q / 127、範囲 [-1, 1] 前提)
  - 重みは層ごとに int8 (スケール = max|W| / 127)
  - バイアスは累積器ドメインの int32
  - 隠れ層の再量子化は右シフトのみ (層ごと一様スケール。
    argmax は正の一様スケールで不変なので分類には十分。
    スコアの絶対値・確率較正は保証しない)

使い方:
  python3 train_mlp.py                # ../examples/DeepDoNano/model_xor.h を生成
  python3 train_mlp.py --seed 7 --epochs 4000 --lr 0.3
  python3 train_mlp.py --out /tmp/model.h
"""

import argparse
import math
import os
import random
import struct
import sys

# ---- データセット (デフォルト: XOR) ----
# 入力は [-1, 1] に正規化済み前提。ラベルはクラスID。
DATASET_X = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
DATASET_Y = [0, 1, 1, 0]
IN_SIZE = 2
HIDDEN_SIZE = 4
OUT_SIZE = 2

MODEL_MAGIC = 0x4453  # 'D','S'
MODEL_VERSION = 1
ACTIVATION_RELU = 1


def train(seed, epochs, lr):
    """float MLP (ReLU + softmax 交差エントロピー) を全バッチ勾配降下で学習。

    戻り値: (params, history)  history は (epoch, loss, accuracy) の列。
    """
    rng = random.Random(seed)

    def init(fan_in, fan_out):
        scale = math.sqrt(2.0 / fan_in)
        return [[rng.gauss(0.0, scale) for _ in range(fan_in)]
                for _ in range(fan_out)]

    w1 = init(IN_SIZE, HIDDEN_SIZE)
    b1 = [0.0] * HIDDEN_SIZE
    w2 = init(HIDDEN_SIZE, OUT_SIZE)
    b2 = [0.0] * OUT_SIZE
    n = len(DATASET_X)
    history = []

    for epoch in range(epochs + 1):
        # 順伝播
        cache = []
        loss = 0.0
        correct = 0
        for x, y in zip(DATASET_X, DATASET_Y):
            h_pre = [sum(w1[j][i] * x[i] for i in range(IN_SIZE)) + b1[j]
                     for j in range(HIDDEN_SIZE)]
            h = [v if v > 0.0 else 0.0 for v in h_pre]
            logits = [sum(w2[k][j] * h[j] for j in range(HIDDEN_SIZE))
                      + b2[k] for k in range(OUT_SIZE)]
            m = max(logits)
            exps = [math.exp(v - m) for v in logits]
            s = sum(exps)
            probs = [e / s for e in exps]
            loss += -math.log(max(probs[y], 1e-12))
            if max(range(OUT_SIZE), key=lambda k: logits[k]) == y:
                correct += 1
            cache.append((x, y, h_pre, h, probs))
        loss /= n
        acc = correct / n
        if epoch % 500 == 0 or epoch == epochs:
            history.append((epoch, loss, acc))
        if epoch == epochs:
            break

        # 逆伝播 (全バッチ平均勾配)
        gw1 = [[0.0] * IN_SIZE for _ in range(HIDDEN_SIZE)]
        gb1 = [0.0] * HIDDEN_SIZE
        gw2 = [[0.0] * HIDDEN_SIZE for _ in range(OUT_SIZE)]
        gb2 = [0.0] * OUT_SIZE
        for x, y, h_pre, h, probs in cache:
            dlogits = list(probs)
            dlogits[y] -= 1.0
            dh = [0.0] * HIDDEN_SIZE
            for k in range(OUT_SIZE):
                gb2[k] += dlogits[k] / n
                for j in range(HIDDEN_SIZE):
                    gw2[k][j] += dlogits[k] * h[j] / n
                    dh[j] += dlogits[k] * w2[k][j]
            for j in range(HIDDEN_SIZE):
                if h_pre[j] <= 0.0:
                    continue
                gb1[j] += dh[j] / n
                for i in range(IN_SIZE):
                    gw1[j][i] += dh[j] * x[i] / n
        for j in range(HIDDEN_SIZE):
            b1[j] -= lr * gb1[j]
            for i in range(IN_SIZE):
                w1[j][i] -= lr * gw1[j][i]
        for k in range(OUT_SIZE):
            b2[k] -= lr * gb2[k]
            for j in range(HIDDEN_SIZE):
                w2[k][j] -= lr * gw2[k][j]

    return (w1, b1, w2, b2), history


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def quantize(params):
    """float パラメータを deep-do-stream 形式へ量子化する。

    戻り値 dict: w1_q, b1_q, w2_q, b2_q, shift1, scales...
    """
    w1, b1, w2, b2 = params

    # 隠れ層の活性スケール決め: データセット上の最大 |h_pre|
    max_h = 0.0
    for x in DATASET_X:
        for j in range(HIDDEN_SIZE):
            v = sum(w1[j][i] * x[i] for i in range(IN_SIZE)) + b1[j]
            max_h = max(max_h, abs(v))
    if max_h == 0.0:
        max_h = 1.0

    w1_scale = max(abs(v) for row in w1 for v in row) / 127.0 or 1.0
    w2_scale = max(abs(v) for row in w2 for v in row) / 127.0 or 1.0

    w1_q = [[clamp(round(v / w1_scale), -128, 127) for v in row]
            for row in w1]
    w2_q = [[clamp(round(v / w2_scale), -128, 127) for v in row]
            for row in w2]

    # 累積器ドメイン: acc1 ~= h_pre / ((1/127) * w1_scale)
    # 隠れ q = relu(h_pre) / max_h * 127 ~= acc1 * (w1_scale / max_h)
    # 再量子化は右シフトのみ。切り上げで q が 127 を超えない側に倒す
    # (範囲の利用率は最大で半分になるが、飽和で情報は潰れない)。
    ratio = w1_scale / max_h
    shift1 = max(0, math.ceil(-math.log2(ratio))) if ratio > 0 else 0

    b1_q = [round(b / (w1_scale / 127.0)) for b in b1]
    # 出力は int32 ロジットのまま argmax する。acc2 のスケールは
    # (max_h/127) * w2_scale だが、argmax には影響しない。
    b2_q = [round(b / ((max_h / 127.0) * w2_scale)) for b in b2]

    return {
        "w1_q": w1_q, "b1_q": b1_q, "w2_q": w2_q, "b2_q": b2_q,
        "shift1": shift1, "w1_scale": w1_scale, "w2_scale": w2_scale,
        "max_h": max_h,
    }


def infer_quantized(qmodel, x_float):
    """C++ 側 (DeepDoStream.h) と同じ整数演算で推論する。行動IDを返す。"""
    x_q = [clamp(round(v * 127.0), -128, 127) for v in x_float]
    hidden = []
    for j in range(HIDDEN_SIZE):
        acc = qmodel["b1_q"][j] + sum(
            x_q[i] * qmodel["w1_q"][j][i] for i in range(IN_SIZE))
        # 丸め付き右シフト (C++ 側と同一)
        shift = qmodel["shift1"]
        if shift > 0:
            acc = (acc + (1 << (shift - 1))) >> shift
        hidden.append(clamp(acc, 0, 127))  # ReLU + 飽和
    logits = []
    for k in range(OUT_SIZE):
        acc = qmodel["b2_q"][k] + sum(
            hidden[j] * qmodel["w2_q"][k][j] for j in range(HIDDEN_SIZE))
        logits.append(acc)
    # 同点は小さいID優先 (決定的タイブレーク、C++ 側と同一)
    best = 0
    for k in range(1, OUT_SIZE):
        if logits[k] > logits[best]:
            best = k
    return best, logits


def crc16_ccitt_false(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 \
                else (crc << 1) & 0xFFFF
    return crc


def model_binary(qmodel):
    """バイナリ形式 (docs/MODEL_FORMAT.md) のバイト列を作る。"""
    payload = bytearray()
    for row in qmodel["w1_q"]:
        payload += struct.pack("<%db" % len(row), *row)
    payload += struct.pack("<%di" % HIDDEN_SIZE, *qmodel["b1_q"])
    for row in qmodel["w2_q"]:
        payload += struct.pack("<%db" % len(row), *row)
    payload += struct.pack("<%di" % OUT_SIZE, *qmodel["b2_q"])
    # ヘッダ16バイト: magic u16 / version u8 / activation u8 /
    # shift1 u8 / reserved u8 / in u16 / hidden u16 / out u16 /
    # payload_len u32 (全てリトルエンディアン)
    header = struct.pack(
        "<HBBBBHHHI",
        MODEL_MAGIC, MODEL_VERSION, ACTIVATION_RELU, qmodel["shift1"], 0,
        IN_SIZE, HIDDEN_SIZE, OUT_SIZE, len(payload))
    body = header + bytes(payload)
    return body + struct.pack("<H", crc16_ccitt_false(body))


def fmt_ints(values, per_line=8, indent="        "):
    flat = []
    for v in values:
        if isinstance(v, (list, tuple)):
            flat.extend(v)
        else:
            flat.append(v)
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append(indent + ", ".join(str(v) for v in flat[i:i + per_line])
                     + ("," if i + per_line < len(flat) else ""))
    return "\n".join(lines)


def render_header(qmodel, meta):
    binary = model_binary(qmodel)
    return """// 生成ファイル: deep-study-stream/train_mlp.py が出力。手で編集しない。
// 再生成: python3 train_mlp.py --seed %(seed)d --epochs %(epochs)d --lr %(lr)s
// 学習記録: task=XOR in=%(in)d hidden=%(hidden)d out=%(out)d
//   float 最終損失=%(loss).6f 精度=%(acc).3f /
//   量子化後精度=%(qacc).3f (学習データ %(n)d 件に対する一致率)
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

static const deepstream::MlpModel<%(in)d, %(hidden)d, %(out)d>
    kXorModel DEEPSTREAM_MODEL_ATTR = {
        0x%(magic)04X, %(version)d, %(activation)d, %(shift1)d, 0,
        {  // w1 [hidden][in]
%(w1)s
        },
        {  // b1 (累積器ドメイン int32)
%(b1)s
        },
        {  // w2 [out][hidden]
%(w2)s
        },
        {  // b2 (累積器ドメイン int32)
%(b2)s
        },
};

// 同一モデルのバイナリ形式 (ROMstream 保存想定)。
// deepstream::load_binary() で検証・読み込みできる。
static const uint8_t kXorModelBinary[] DEEPSTREAM_MODEL_ATTR = {
%(binary)s
};
static const uint16_t kXorModelBinarySize =
    (uint16_t)sizeof(kXorModelBinary);

}  // namespace deepstream_generated

#endif  // DEEPSTREAM_GENERATED_MODEL_XOR_H
""" % {
        "seed": meta["seed"], "epochs": meta["epochs"],
        "lr": repr(meta["lr"]), "in": IN_SIZE, "hidden": HIDDEN_SIZE,
        "out": OUT_SIZE, "loss": meta["loss"], "acc": meta["acc"],
        "qacc": meta["qacc"], "n": len(DATASET_X),
        "magic": MODEL_MAGIC, "version": MODEL_VERSION,
        "activation": ACTIVATION_RELU, "shift1": qmodel["shift1"],
        "w1": fmt_ints(qmodel["w1_q"]), "b1": fmt_ints(qmodel["b1_q"]),
        "w2": fmt_ints(qmodel["w2_q"]), "b2": fmt_ints(qmodel["b2_q"]),
        "binary": fmt_ints(list(binary), per_line=12),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--out", default=None,
                        help="出力ヘッダ (既定: ../examples/DeepDoNano/model_xor.h)")
    args = parser.parse_args(argv)

    print("deep-study-stream: task=XOR in=%d hidden=%d out=%d "
          "seed=%d epochs=%d lr=%s"
          % (IN_SIZE, HIDDEN_SIZE, OUT_SIZE, args.seed, args.epochs,
             repr(args.lr)))
    params, history = train(args.seed, args.epochs, args.lr)
    for epoch, loss, acc in history:
        print("  epoch %5d  loss %.6f  accuracy %.3f" % (epoch, loss, acc))
    final_loss, final_acc = history[-1][1], history[-1][2]

    qmodel = quantize(params)
    q_correct = sum(
        1 for x, y in zip(DATASET_X, DATASET_Y)
        if infer_quantized(qmodel, x)[0] == y)
    q_acc = q_correct / len(DATASET_X)
    print("quantized: shift1=%d w1_scale=%.6f w2_scale=%.6f max_h=%.4f"
          % (qmodel["shift1"], qmodel["w1_scale"], qmodel["w2_scale"],
             qmodel["max_h"]))
    print("quantized accuracy %.3f (%d/%d on training data)"
          % (q_acc, q_correct, len(DATASET_X)))
    for x, y in zip(DATASET_X, DATASET_Y):
        action, logits = infer_quantized(qmodel, x)
        print("  x=%s -> action %d (logits %s, label %d)"
              % (x, action, logits, y))

    out = args.out
    if out is None:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "examples", "DeepDoNano", "model_xor.h")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    meta = {"seed": args.seed, "epochs": args.epochs, "lr": args.lr,
            "loss": final_loss, "acc": final_acc, "qacc": q_acc}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(render_header(qmodel, meta))
    print("wrote %s" % out)

    if final_acc < 1.0 or q_acc < 1.0:
        print("WARNING: accuracy target (1.000) not reached",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
