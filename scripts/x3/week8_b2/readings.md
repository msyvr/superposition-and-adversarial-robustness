# X3's readings against their registered expectations

Pipeline check: source raw count 52.366 against P5's 52.366 (+0.00%): met.

| input | measure | condition | k | expected | change at each seed | reading |
|---|---|---|---|---|---|---|
| double | count | raw |  | rises | +7.2913, +8.5082 | met |
| double | count | rescale |  | unchanged | +0, +0 | met |
| double | count | standardize |  | unchanged | +0, +0 | met |
| double | topk | raw | 8 (secondary) | unchanged | -0.00068773, -0.0004461 | met |
| double | topk | raw | 16 | unchanged | -0.00020743, -0.00019139 | met |
| double | topk | raw | 32 (secondary) | unchanged | -0.000946, -0.00047172 | not met |
| double | topk | rescale | 8 (secondary) | unchanged | +0, +0 | met |
| double | topk | rescale | 16 | unchanged | +0, +0 | met |
| double | topk | rescale | 32 (secondary) | unchanged | +0, +0 | met |
| double | topk | standardize | 8 (secondary) | unchanged | +0, +0 | met |
| double | topk | standardize | 16 | unchanged | +0, +0 | met |
| double | topk | standardize | 32 (secondary) | unchanged | +0, +0 | met |
| tight_frame | count | raw |  | falls | +2.3677, +2.1778 | not met |
| tight_frame | count | rescale |  | falls | +2.9642, +0.94068 | not met |
| tight_frame | count | standardize |  | falls | +21.409, +22.134 | not met |
| tight_frame | topk | raw | 8 (secondary) | falls | -0.0013692, -0.0014275 | met |
| tight_frame | topk | raw | 16 | falls | -0.00052717, -0.00077701 | met |
| tight_frame | topk | raw | 32 (secondary) | falls | -0.0038598, +0.0013429 | mixed |
| tight_frame | topk | rescale | 8 (secondary) | falls | -0.0015913, -0.0010324 | met |
| tight_frame | topk | rescale | 16 | falls | -0.00075717, -0.00074284 | met |
| tight_frame | topk | rescale | 32 (secondary) | falls | +0.00050436, -0.0026315 | mixed |
| tight_frame | topk | standardize | 8 (secondary) | falls | +0.0029115, +0.002956 | not met |
| tight_frame | topk | standardize | 16 | falls | +0.0019182, +0.00013674 | not met |
| tight_frame | topk | standardize | 32 (secondary) | falls | +0.00057056, +7.7524e-05 | not met |
| drop | count | raw |  | falls | -4.6004, -5.7486 | met |
| drop | count | rescale |  | falls | -3.1163, -4.0844 | met |
| drop | count | standardize |  | falls | -10.509, -10.361 | met |
| drop | topk | raw | 8 (secondary) | falls | -0.0032489, -0.0027624 | met |
| drop | topk | raw | 16 | falls | -0.0024122, -0.0022176 | met |
| drop | topk | raw | 32 (secondary) | falls | -0.0059147, -0.0010992 | met |
| drop | topk | rescale | 8 (secondary) | falls | -0.0035793, -0.0030988 | met |
| drop | topk | rescale | 16 | falls | -0.0027329, -0.0022834 | met |
| drop | topk | rescale | 32 (secondary) | falls | +0.0023168, -0.0057721 | mixed |
| drop | topk | standardize | 8 (secondary) | falls | -0.0010025, +0.00032702 | mixed |
| drop | topk | standardize | 16 | falls | -0.001899, -0.0033606 | met |
| drop | topk | standardize | 32 (secondary) | falls | -0.0019745, -0.0019433 | met |

Scale-penalty identity (doubled raw count against x-hat at half the penalty, two-seed means): 46.499 against 45.983 (+1.12%): met. At each seed: seed 1001: 45.424 against 45.221 (+0.45%), seed 1002: 47.573 against 46.745 (+1.77%).
