# deepstream

[日本語](README.md)

Version **0.1.0**

> **Hardware not verified**: no real board (Arduino Nano hardware,
> real sensor hookup) has been tested. Verification so far covers
> host tests, byte-identical re-runs of the Python training
> script, and a Nano compile; inference timing and quantization
> accuracy on tasks other than XOR are not guaranteed. Read
> "Verification status" below.

The minimal form of a reinforcement-learning series with training
and inference/execution clearly separated. **The part that runs on
the microcontroller (deep-do) contains no training, no
backpropagation and no dynamic allocation.** Training happens on a
PC (deep-study) and the int8-quantized model is handed over as a
generated header. deep-do and deep-study are not split; both are
bundled in this single repository.

The default target task is small classification / action selection
(quantized sensor state -> action ID). The sample is XOR
classification (2->4->2) and is not fixed to any specific robot
task. **What to actually train is still undecided** (target task
and data collection are open decisions).

The Arduino library is defined by the Arduino side (deep-do):
`library.properties` has `includes=DeepDoStream.h`. The training
side Python (`deep-study-stream/train_mlp.py`) is a bundled extra
and is not part of the Arduino build (run it on a PC).

## Layout

| File | Role |
| :--- | :--- |
| `src/DeepDoStream.h` | Inference core (deep-do). int8 MLP inference + Q-table action selection + quantization helpers. C++11 header-only, Arduino-independent, C headers only |
| `src/DeepDoStreamAvrProgmem.h` | AVR PROGMEM reader (opt-in). Model in Flash, zero model RAM |
| `examples/DeepDoNano/` | Minimal Nano sketch (bundled generated model `model_xor.h`, PROGMEM placement) |
| `examples/DeepDoNano/model_xor.h` | Generated model header (origin and regeneration below; do not edit by hand) |
| `deep-study-stream/train_mlp.py` | Training side (deep-study, bundled extra). Dependency-free pure Python, deterministic with a fixed seed. Not part of the Arduino build |
| [`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) | Model format v1 specification (quantization, header/binary forms, version/shape mismatch handling; Japanese) |
| `tests/host_test.cpp` | Host tests (hand-computed match, quantization boundaries, generated-model round trip, binary validation, Q-table) |
| `tests/invalid_shape.cpp` | Confirms shape mismatch is rejected at compile time |

Connection points (no real library dependencies are pulled in):

- Input: sensor values from IMUstream etc., quantized to an int8
  sequence with `quantize_fixed()` / `quantize_q7()` under a
  [-1, 1] assumption.
- Output: an action ID (uint8_t). Mapping it to Servostream /
  `servo::` etc. is the caller's job.
- Weight storage: by default the generated header's const values
  (PROGMEM on AVR). For ROMstream storage, use the binary form
  plus `load_binary()`.

## Model format v1 (summary)

The authoritative specification is
[`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) (Japanese). Summary:

- One-hidden-layer MLP `In -> Hidden -> Out` (each 1..256,
  compile-time constants; the bound keeps int32 accumulation from
  overflowing). The Q-table (state x action int16) is a separate
  form emitted as a fixed-size array by the generator.
- Inputs and hidden activations are symmetric int8
  (real ~= q / 127, range [-1, 1] assumed, out-of-range clamped).
  Weights are per-layer int8 (scale = max|W| / 127, chosen by the
  training side; the inference side does not hold the scale).
  Biases are int32 in the accumulator domain (abs <= 2^30).
- Hidden-layer requantization is a rounded right shift `shift1`
  (0..24) only (no multiplier). Activation is Identity / ReLU /
  HardTanh, hidden layer only. Output is argmax over int32 logits
  (ties go to the smaller ID). Because the scale is uniform per
  layer, **absolute score values and probability calibration are
  not guaranteed** (classification / action selection only).
- Two storage forms. A. C++ header form (default): `static const`
  values in the generated header. On AVR, defining
  `DEEPSTREAM_MODEL_PROGMEM` before including it places the model
  in PROGMEM, read via `ProgmemReader` with zero model RAM.
  B. Binary form: 16-byte header + payload + CRC-16/CCITT-FALSE
  (all little-endian, intended for ROMstream storage).
  `load_binary()` validates it and converts it to a RAM model.
- A version mismatch stops with `ErrorVersionMismatch`; no
  migration is attempted. Shape mismatches are rejected at compile
  time where the type system can, and fail at runtime otherwise
  (output arguments are left unchanged).

## Training procedure (deep-study, pure Python)

Dependency-free pure Python (no numpy). The default task is XOR
classification (2 inputs -> 4 hidden -> 2 outputs, 4 samples,
inputs assumed normalized to [-1, 1]). A float MLP (ReLU +
softmax cross-entropy) is trained with full-batch gradient
descent, int8-quantized, and emitted as a C++ header. The
generated header contains no timestamps, so the same seed and
hyperparameters produce identical output (deterministic and
reproducible).

```sh
# From the repository root. Default output is
# examples/DeepDoNano/model_xor.h
python3 deep-study-stream/train_mlp.py
# Same seed -> same output (deterministic). --seed / --epochs / --lr
python3 deep-study-stream/train_mlp.py --seed 42 --epochs 4000 --lr 0.3
python3 deep-study-stream/train_mlp.py --out /tmp/model.h
```

### Generated model header: origin and regeneration

- `examples/DeepDoNano/model_xor.h` originates from
  `deep-study-stream/train_mlp.py`; it is not hand-written. The
  header comment records the regeneration command and the training
  record (seed, loss, accuracy). Do not edit it by hand.
- Regenerate with the command above (defaults: seed=42,
  epochs=4000, lr=0.3). A re-run is byte-identical to the bundled
  header (the host test script `tests/run_host_tests.sh` checks
  this on every run).
- For another task, replace the dataset (`DATASET_X` /
  `DATASET_Y`) and layer sizes (`IN_SIZE` / `HIDDEN_SIZE` /
  `OUT_SIZE`) in the script, following
  [`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md).

## Inference side usage (deep-do)

```cpp
#include <avr/pgmspace.h>
#define DEEPSTREAM_MODEL_PROGMEM
#include "DeepDoStream.h"
#include "DeepDoStreamAvrProgmem.h"
#include "model_xor.h"  // generated header

deepstream::Mlp<2, 4, 2, deepstream::ProgmemReader> mlp(
    deepstream_generated::kXorModel);

const int8_t input[2] = {
    deepstream::quantize_fixed(accel_x_raw, 16384),  // e.g. +/-2g raw
    deepstream::quantize_fixed(gyro_z_raw, 131 * 250)};
uint8_t action = 0;
if (mlp.infer(input, action)) {
    // map action to servo commands etc. (caller's job)
} else {
    // mlp.last_error(): BadModel / VersionMismatch etc. sticky
    mlp.clear();
}
```

## API summary

- `Mlp<In, Hidden, Out, Reader=RamReader>`: layer sizes are
  compile-time constants. `infer(input, action)` /
  `infer_scores(input, scores)` (int32 logits). Input length is
  fixed by type and shape mismatch is rejected at compile time.
  The runtime-length form `infer(ptr, len, action)` fails on
  mismatch (`ErrorShapeMismatch`).
- Accumulation is int32 and requantization is a rounded right
  shift only (integer arithmetic only). The float path
  (`quantize_q7()` / `dequantize_q7()`) is opt-in; float code is
  absent unless called.
- `QTable<StateCount, ActionCount, Reader>`: argmax action
  selection over int16 Q values. Ties go to the smaller action ID
  (deterministic). An out-of-range state ID fails
  (`ErrorOutOfRange`). **Q values are never trained or updated**
  (read-only).
- `argmax(scores)`: ties go to the smaller index.
- `load_binary(model, data, len)`: validates and loads the binary
  form. On failure the destination is unchanged.
- State vocabulary is unified with the other Stream libraries:
  `good` / `fail`, sticky, `clear()` resets only the state.
  Output arguments are unchanged on failure.

## Non-goals (honestly)

- A full reinforcement-learning environment (environment hookup,
  experience accumulation, reward design), GPU training,
  autodiff frameworks, online learning (weight/Q updates on the
  microcontroller).
- Multiple hidden layers, convolution, recurrence, per-channel
  quantization, score probability calibration. These would come
  with a format version bump
  ([`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md)).
- Training-data collection itself. Sensor logging and labeling
  are the caller's combination (WiFistream / BLEstream /
  ROMstream, ...); deepstream covers the format and the inference
  engine.

## Verification status (recorded by layer)

- Host C++: **102 checks, all passing** (hand-computed match,
  requantization shift rounding, saturation -128/127, quantization
  clamping, argmax ties, Q-table selection and out-of-range,
  invalid-model fail/sticky, generated XOR model classification
  4/4 with logits exactly matching the Python side, binary round
  trip / corruption / version mismatch / shape mismatch).
  `g++ -std=c++11 -Wall -Wextra -Werror`, ASan+UBSan also pass.
  The shape-mismatch compile failure is also confirmed.
- Python training: seed=42, 4000 epochs, lr=0.3, loss
  0.916519 -> **0.000109**, float accuracy 1.000,
  **quantized accuracy 1.000 (4/4 training samples)**.
  A re-run produces a header byte-identical to the bundled one
  (deterministic).
- Real compile: the minimal sketch with the generated model,
  [`examples/DeepDoNano/`](examples/DeepDoNano/), builds for
  Arduino Nano (`arduino:avr:nano`, AVR core 1.8.8).
  **Flash 4,090 B / 30,720 B, RAM 303 B / 2,048 B** (including
  Serial output; the model is in PROGMEM and not in RAM).
- Hardware: **not done**.

### Hardware check points (when done)

1. Flash a Nano and confirm Serial prints `model ok` and the XOR
   action IDs (0,1,1,0 in order) once per second.
2. Hook up IMUstream, feed quantized real sensor values, and
   confirm the action ID follows posture changes (after the
   target task is decided).
3. Confirm the inference period does not squeeze the control loop
   (servo updates etc.); measure `infer()` with `micros()`.

## Open decisions

1. **Target task**: what to train (e.g. posture classification,
   obstacle-avoidance action selection, line-trace state
   classification), including data collection.
2. Future shape of the training side: extend pure Python, or
   allow dependencies such as numpy.

## License

See [LICENSE](LICENSE) (Low Copyright Custom License v2.4).
The Japanese text is the authoritative version. The training-side
Python and the generated model header are bundled extras under the
same license.

## Internal development material

and is not included on the public side.
[`docs/MODEL_FORMAT.md`](docs/MODEL_FORMAT.md) is the public model
format specification, not internal material.
