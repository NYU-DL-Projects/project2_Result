# Can the endpoints sample correct answers to their remaining fitting mistakes?

Both frozen endpoints sampled 32 whole responses per expression on the same NVIDIA L4, with the Q21-check prompt, temperature 1, unrestricted top-p and top-k, the native repetition penalty of 1.1, and a 128-token cap. Sampling covered 4 of 11 unique fitting errors missed by one or both endpoints. Shared misses came first, with lexical order breaking ties. The comparison endpoint was chosen by fitting accuracy, then by hard fitting accuracy, before examining any sampled responses. The rates describe these difficult training expressions only.

| Endpoint | Exact draws | Correct linked draws | Expressions with a correct linked draw | Expressions with zero exact draws | Token-cap hits |
|---|---:|---:|---:|---:|---:|
| T109/protected | 2/128 | 2/128 | 2/4 | 2 | 0 |
| T111/window | 5/128 | 5/128 | 3/4 | 1 | 0 |
