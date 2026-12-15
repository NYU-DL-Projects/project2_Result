# Did confirmed policy-update alternatives repair full training questions?

Parent and endpoint use identical greedy batch-48 settings and the full original question. The repair and guard subsets come from the frozen training screen. That screen can supply a prefix or use a different batch size. The parent-correct column records what the parent actually answered in this replay.

| Endpoint | Training expressions | Questions | Parent correct | Endpoint correct | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|
| T111/first | All fitting | 1484 | 1470 | 1474 | 7 | 3 |
| T111/first | Multiply–subtract fitting | 234 | 222 | 224 | 5 | 3 |
| T111/first | Confirmed alternatives on source misses | 12 | 1 | 7 | 6 | 0 |
| T111/first | Outside the update groups | 1472 | 1469 | 1467 | 1 | 3 |
| T111/window | All fitting | 1484 | 1470 | 1477 | 9 | 2 |
| T111/window | Multiply–subtract fitting | 234 | 222 | 227 | 7 | 2 |
| T111/window | Confirmed alternatives on source misses | 12 | 1 | 8 | 7 | 0 |
| T111/window | Outside the update groups | 1472 | 1469 | 1469 | 2 | 2 |
| T112/ordinary | All fitting | 1484 | 1472 | 1473 | 7 | 6 |
| T112/ordinary | Multiply–subtract fitting | 234 | 224 | 223 | 5 | 6 |
| T112/ordinary | Confirmed alternatives on source misses | 10 | 0 | 7 | 7 | 0 |
| T112/ordinary | Confirmed alternatives on source hits | 27 | 27 | 23 | 0 | 4 |
| T112/ordinary | Outside the update groups | 1447 | 1445 | 1443 | 0 | 2 |
| T112/guard-kl | All fitting | 1484 | 1472 | 1476 | 7 | 3 |
| T112/guard-kl | Multiply–subtract fitting | 234 | 224 | 226 | 5 | 3 |
| T112/guard-kl | Confirmed alternatives on source misses | 10 | 0 | 7 | 7 | 0 |
| T112/guard-kl | Confirmed alternatives on source hits | 27 | 27 | 25 | 0 | 2 |
| T112/guard-kl | Outside the update groups | 1447 | 1445 | 1444 | 0 | 1 |
| T113/equal | All fitting | 1484 | 1470 | 1470 | 4 | 4 |
| T113/equal | Multiply–subtract fitting | 234 | 222 | 220 | 2 | 4 |
| T113/equal | Related single-operation updates | 24 | 24 | 24 | 0 | 0 |
| T113/equal | Other single-operation updates | 23 | 22 | 23 | 1 | 0 |
| T113/equal | Hard questions sharing a factor and digit with an actual update | 38 | 36 | 37 | 1 | 0 |
| T113/equal | Hard questions without that overlap | 196 | 186 | 183 | 1 | 4 |
| T113/equal | Outside the update groups | 1437 | 1424 | 1423 | 3 | 4 |
| T113/shared | All fitting | 1484 | 1470 | 1468 | 3 | 5 |
| T113/shared | Multiply–subtract fitting | 234 | 222 | 219 | 1 | 4 |
| T113/shared | Related single-operation updates | 24 | 24 | 24 | 0 | 0 |
| T113/shared | Other single-operation updates | 23 | 22 | 22 | 1 | 1 |
| T113/shared | Hard questions sharing a factor and digit with an actual update | 38 | 36 | 37 | 1 | 0 |
| T113/shared | Hard questions without that overlap | 196 | 186 | 182 | 0 | 4 |
| T113/shared | Outside the update groups | 1437 | 1424 | 1422 | 2 | 4 |
| T114/equal | All fitting | 1484 | 1470 | 1473 | 6 | 3 |
| T114/equal | Multiply–subtract fitting | 234 | 220 | 223 | 6 | 3 |
| T114/equal | Confirmed alternatives on source misses | 9 | 1 | 5 | 4 | 0 |
| T114/equal | Confirmed alternatives on source hits | 30 | 29 | 29 | 1 | 1 |
| T114/equal | Outside the update groups | 1445 | 1440 | 1439 | 1 | 2 |
| T114/native | All fitting | 1484 | 1470 | 1475 | 6 | 1 |
| T114/native | Multiply–subtract fitting | 234 | 220 | 225 | 6 | 1 |
| T114/native | Confirmed alternatives on source misses | 9 | 1 | 4 | 3 | 0 |
| T114/native | Confirmed alternatives on source hits | 30 | 29 | 30 | 1 | 0 |
| T114/native | Outside the update groups | 1445 | 1440 | 1441 | 2 | 1 |
