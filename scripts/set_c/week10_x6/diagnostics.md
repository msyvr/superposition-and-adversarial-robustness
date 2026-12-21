# X6 projected features, December 20

NCSA job 13348907, H100, 5,000 matched CIFAR-100 training examples. Original recipe, Linux path correction documented in [x6_revision.json](x6_revision.json). Positive error differences contradict the registered prediction for standardized and globally rescaled k=16 at both seeds. Raw and count differences are descriptive. One predecessor pair, with differing final activations. No causal estimate or claim of convergence.

| Condition | NCL minus CL | Seed 1001 | Seed 1002 | Mean |
|---|---|---:|---:|---:|
| raw | Effective count | +126.897240 | +126.521156 | +126.709198 |
| raw | TopK error k=8 | +0.109205 | +0.113539 | +0.111372 |
| raw | TopK error k=16 | +0.081704 | +0.082334 | +0.082019 |
| raw | TopK error k=32 | +0.065949 | +0.065922 | +0.065936 |
| rescale | Effective count | +127.314250 | +126.581906 | +126.948078 |
| rescale | TopK error k=8 | +0.107791 | +0.112885 | +0.110338 |
| rescale | TopK error k=16 | +0.081230 | +0.082337 | +0.081784 |
| rescale | TopK error k=32 | +0.066976 | +0.066847 | +0.066911 |
| standardize | Effective count | +133.455760 | +130.089273 | +131.772516 |
| standardize | TopK error k=8 | +0.123720 | +0.126048 | +0.124884 |
| standardize | TopK error k=16 | +0.095936 | +0.096558 | +0.096247 |
| standardize | TopK error k=32 | +0.082275 | +0.082581 | +0.082428 |

## Diagnostics at the 50-epoch budget

| Model | Condition | k | Seed | Dead fraction | Loss decline 41 to 50 |
|---|---|---:|---:|---:|---:|
| CL | raw | 8 | 1001 | 0.212891 | 0.150119 |
| CL | raw | 8 | 1002 | 0.207031 | 0.147947 |
| CL | raw | 16 | 1001 | 0.065430 | 0.150543 |
| CL | raw | 16 | 1002 | 0.066895 | 0.150026 |
| CL | raw | 32 | 1001 | 0.006348 | 0.159541 |
| CL | raw | 32 | 1002 | 0.004395 | 0.158239 |
| CL | rescale | 8 | 1001 | 0.212891 | 0.150119 |
| CL | rescale | 8 | 1002 | 0.207031 | 0.147947 |
| CL | rescale | 16 | 1001 | 0.065430 | 0.150543 |
| CL | rescale | 16 | 1002 | 0.066895 | 0.150026 |
| CL | rescale | 32 | 1001 | 0.006348 | 0.159541 |
| CL | rescale | 32 | 1002 | 0.004395 | 0.158239 |
| CL | standardize | 8 | 1001 | 0.209961 | 0.147333 |
| CL | standardize | 8 | 1002 | 0.204590 | 0.148681 |
| CL | standardize | 16 | 1001 | 0.056641 | 0.149799 |
| CL | standardize | 16 | 1002 | 0.074219 | 0.149522 |
| CL | standardize | 32 | 1001 | 0.005859 | 0.157836 |
| CL | standardize | 32 | 1002 | 0.003906 | 0.157922 |
| NCL | raw | 8 | 1001 | 0.110840 | 0.135423 |
| NCL | raw | 8 | 1002 | 0.105957 | 0.136980 |
| NCL | raw | 16 | 1001 | 0.006836 | 0.139413 |
| NCL | raw | 16 | 1002 | 0.005859 | 0.139903 |
| NCL | raw | 32 | 1001 | 0.000000 | 0.132087 |
| NCL | raw | 32 | 1002 | 0.000000 | 0.130204 |
| NCL | rescale | 8 | 1001 | 0.098145 | 0.138102 |
| NCL | rescale | 8 | 1002 | 0.105957 | 0.137574 |
| NCL | rescale | 16 | 1001 | 0.006836 | 0.139808 |
| NCL | rescale | 16 | 1002 | 0.005859 | 0.139268 |
| NCL | rescale | 32 | 1001 | 0.000000 | 0.132224 |
| NCL | rescale | 32 | 1002 | 0.000000 | 0.132540 |
| NCL | standardize | 8 | 1001 | 0.073730 | 0.135889 |
| NCL | standardize | 8 | 1002 | 0.071777 | 0.135509 |
| NCL | standardize | 16 | 1001 | 0.002930 | 0.138611 |
| NCL | standardize | 16 | 1002 | 0.003418 | 0.139494 |
| NCL | standardize | 32 | 1001 | 0.000000 | 0.134755 |
| NCL | standardize | 32 | 1002 | 0.000000 | 0.132763 |
