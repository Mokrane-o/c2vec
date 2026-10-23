# c2rvv Evaluation Report: tinyImageClass
**ONNX File:** `tinyImageClass.onnx`  
**Test Harness:** `test_tinyimageclass.c`  
**Execution Timestamp:** Fri 23 Oct 2026 07:34:03 PM CEST

---
## Mode: `conv_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.000157
  automobile 0.000003
  bird       0.000028
  cat        0.641599
  deer       0.005567
  dog        0.000000
  frog       0.000310
  horse      0.000482
  ship       0.351769
  truck      0.000084
RVV: cat (class 4, confidence 0.641599)
```

## Mode: `silu_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `relu_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `concat_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `reshape_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `matmul_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `transpose_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `resize_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `maxpool_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `softmax_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `sigmoid_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `split_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `elementwise_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.000157
  automobile 0.000003
  bird       0.000028
  cat        0.641602
  deer       0.005567
  dog        0.000000
  frog       0.000310
  horse      0.000482
  ship       0.351767
  truck      0.000084
RVV: cat (class 4, confidence 0.641602)
```

## Mode: `slice_only`
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
RVV: deer (class 5, confidence 0.756990)
```

## Mode: `standard` (Full Conversion)
```text
TinyImageClass on a zero-filled 32x32 RGB input:
C probabilities:
  airplane   0.017501
  automobile 0.000221
  bird       0.011690
  cat        0.072258
  deer       0.756990
  dog        0.000008
  frog       0.007443
  horse      0.016540
  ship       0.117273
  truck      0.000077
C: deer (class 5, confidence 0.756990)
RVV probabilities:
  airplane   0.000157
  automobile 0.000003
  bird       0.000028
  cat        0.641599
  deer       0.005567
  dog        0.000000
  frog       0.000310
  horse      0.000482
  ship       0.351769
  truck      0.000084
RVV: cat (class 4, confidence 0.641599)
```

