# c2rvv Evaluation Report: vit-layer6
**ONNX File:** `vit-layer6.onnx`  
**Test Harness:** `test_vit_layer6.c`  
**Execution Timestamp:** Fri 23 Oct 2026 07:16:20 PM CEST

---
## Mode: `conv_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `silu_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `relu_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `concat_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `reshape_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `matmul_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263209
  automobile -3.821989
  bird       0.619072
  cat        1.441784
  deer       -0.301359
  dog        1.118502
  frog       -1.427534
  horse      -2.143752
  ship       2.440059
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263209)
```

## Mode: `transpose_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `resize_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `maxpool_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `softmax_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263208
  automobile -3.821990
  bird       0.619071
  cat        1.441784
  deer       -0.301359
  dog        1.118501
  frog       -1.427534
  horse      -2.143752
  ship       2.440060
  truck      -1.999370
RVV: airplane (class 1, confidence 3.263208)
```

## Mode: `sigmoid_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `split_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `elementwise_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   0.076694
  automobile -0.338699
  bird       0.623783
  cat        -0.293266
  deer       0.802813
  dog        -0.272448
  frog       -0.258675
  horse      0.470065
  ship       0.259938
  truck      -0.744151
RVV: deer (class 5, confidence 0.802813)
```

## Mode: `slice_only`
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
RVV: airplane (class 1, confidence 3.263210)
```

## Mode: `standard` (Full Conversion)
```text
VitLayer6 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   3.263210
  automobile -3.821989
  bird       0.619071
  cat        1.441783
  deer       -0.301359
  dog        1.118502
  frog       -1.427535
  horse      -2.143752
  ship       2.440060
  truck      -1.999371
C: airplane (class 1, confidence 3.263210)
RVV probabilities:
  airplane   0.076694
  automobile -0.338699
  bird       0.623784
  cat        -0.293266
  deer       0.802813
  dog        -0.272448
  frog       -0.258675
  horse      0.470065
  ship       0.259938
  truck      -0.744151
RVV: deer (class 5, confidence 0.802813)
```

