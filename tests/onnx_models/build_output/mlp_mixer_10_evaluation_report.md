# c2rvv Evaluation Report: mlp_mixer_10
**ONNX File:** `mlp_mixer_10.onnx`  
**Test Harness:** `test_mlp_mixer_10.c`  
**Execution Timestamp:** Fri 23 Oct 2026 07:25:25 PM CEST

---
## Mode: `conv_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `silu_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `relu_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `concat_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `reshape_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `matmul_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `transpose_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `resize_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.849280
  automobile 0.150720
  bird       0.000000
  cat        0.000000
  deer       0.000000
  dog        0.000000
  frog       0.000000
  horse      0.000000
  ship       0.000000
  truck      0.000000
RVV: airplane (class 1, confidence 0.849280)
```

## Mode: `maxpool_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `softmax_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `sigmoid_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `split_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
RVV: cat (class 4, confidence 0.981785)
```

## Mode: `elementwise_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.376255
  automobile 0.029952
  bird       0.000629
  cat        0.070207
  deer       0.027006
  dog        0.003016
  frog       0.000262
  horse      0.054852
  ship       0.308409
  truck      0.129412
RVV: airplane (class 1, confidence 0.376255)
```

## Mode: `slice_only`
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.102412
  automobile 0.100476
  bird       0.099769
  cat        0.112421
  deer       0.099416
  dog        0.101848
  frog       0.095164
  horse      0.096074
  ship       0.097488
  truck      0.094934
RVV: cat (class 4, confidence 0.112421)
```

## Mode: `standard` (Full Conversion)
```text
MLPMixer10 on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017912
  automobile 0.000119
  bird       0.000010
  cat        0.981785
  deer       0.000011
  dog        0.000022
  frog       0.000001
  horse      0.000000
  ship       0.000136
  truck      0.000005
C: cat (class 4, confidence 0.981785)
RVV probabilities:
  airplane   0.000029
  automobile 0.001312
  bird       0.000016
  cat        0.000006
  deer       0.001211
  dog        0.000038
  frog       0.997363
  horse      0.000002
  ship       0.000023
  truck      0.000000
RVV: frog (class 7, confidence 0.997363)
```

