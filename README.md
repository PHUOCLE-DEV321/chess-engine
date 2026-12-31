# Tesla-TSW
Built with assistance from Gemini
**Tesla-TSW** is a UCI chess engine powered by the **`TSWAVE01 v6`** wave-interference neural evaluation, updated incrementally per move with AVX2 and bitboard Finny Tables.

## Architecture (`TSWAVE01 v6`)

| Component | Value |
|---|---|
| Input King Buckets | `32` (own king, horizontal mirror) |
| Accumulator Width | `256` lanes (`128` coherent + `128` half-wave rectified) |
| Activation | Coherent complex wave + clamped half-wave rectified `[0..2048]` |
| Output Perspective | Asymmetric `[STM, NSTM]` heads |
| Output Buckets | `16` (grouped by piece count, every 2 pieces) |
| Direct Material (DC) | `5` int32 lanes per bucket |
| Model File | `models/tsw_v6.tsw` (`12,608,168` bytes) |

## Structure

```text
Tesla-TSW/
├── src/
│   ├── board.h
│   ├── eval.h
│   ├── lfnn_v4_eval.h
│   ├── main_api.cpp
│   ├── meta_eval.h
│   ├── movegen.h
│   ├── polyglot.h
│   ├── pure_nnue.h
│   ├── search.cpp
│   ├── search.h
│   ├── syzygy.h
│   ├── uci_main.cpp
│   └── wave_eval.h
├── models/
│   └── tsw_v6.tsw
├── build.cmd
├── .gitignore
└── README.md
```

## Requirements

- Windows 10/11 (x86-64, AVX2 CPU)
- MinGW-w64 `g++` (C++20, static pthread support)

## Build

```bat
build.cmd
```

This compiles `src\*.cpp` into a standalone `tesla_tsw.exe`.

## Usage (UCI)

`tesla_tsw.exe` automatically loads `models/tsw_v6.tsw` on startup. Run it directly in any UCI GUI, or test from a terminal:

```text
uci
setoption name Threads value 4
setoption name Hash value 256
isready
bench 16 1 8
quit
```

To specify a different `.tsw` weight file manually:

```text
setoption name MetaEvalPath value path/to/model.tsw
setoption name UseMetaEval value true
```
