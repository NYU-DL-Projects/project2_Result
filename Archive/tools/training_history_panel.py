"""Training expressions that gave both correct and incorrect linked answers in T87, T89 or T90."""

# Reconstruct from these published training logs and the course training labels.
SOURCE_LOGS = {
    "12-07-02-47_D_grpo-reward-sampling-T87-fromT86-opening-credit/uniform.jsonl":
        "2ad9bc7b3a3ceb991e27fc1efc338909cb042f6ef27e2c7b8b8f6b75b1c1d1ce",
    "12-07-02-47_D_grpo-reward-sampling-T87-fromT86-opening-credit/first-choice.jsonl":
        "6bb343cd67fb43d3c2a2bbe975641ac8450d97312d22b2f112fe242662121c21",
    "12-07-03-13_D_grpo-reward-sampling-T89-fromT87-mixed-opening/control.jsonl":
        "ec1be89f6f7351415a6f49716a6584be5c8272b081d472ef2f1a118c801a7295",
    "12-07-03-13_D_grpo-reward-sampling-T89-fromT87-mixed-opening/tens-place.jsonl":
        "94ae374d3a48f1d6b58373815bee1d558853516bacba5649050e1b16df0314fc",
    "12-07-03-35_D_grpo-reward-sampling-T90-fromT89-linked-outcomes/control.jsonl":
        "3dc15bfcb5660f4340891c1af1e3bd9ca38a9a1a3c3bc65b06b13851a9951510",
    "12-07-03-35_D_grpo-reward-sampling-T90-fromT89-linked-outcomes/suffix.jsonl":
        "54bdd95f67a2df572e2a2ce55e815e3c007444435ca398dee74a4118f84195fb",
}

MIXED_EXPRESSIONS = (
    "13 * 78 - 29",
    "15 * 51 - 36",
    "20 * 99 - 40",
    "22 * 31 - 87",
    "22 * 92 - 40",
    "22 * 98 - 32",
    "24 * 44 - 97",
    "26 * 56 - 56",
    "28 * 51 - 31",
    "28 * 65 - 11",
    "32 * 95 - 53",
    "34 * 96 - 70",
    "35 * 58 - 41",
    "38 * 96 - 25",
    "39 * 95 - 36",
    "42 * 95 - 35",
    "43 * 45 - 75",
    "43 * 61 - 12",
    "43 * 98 - 45",
    "45 * 88 - 41",
    "47 * 72 - 75",
    "47 * 79 - 19",
    "51 * 56 - 81",
    "52 * 96 - 72",
    "53 * 58 - 35",
    "53 * 99 - 45",
    "55 * 94 - 78",
    "58 * 84 - 23",
    "58 * 96 - 36",
    "58 * 99 - 18",
    "59 * 95 - 38",
    "61 * 94 - 87",
    "62 * 87 - 90",
    "68 * 78 - 82",
    "69 * 89 - 90",
    "72 * 72 - 89",
    "75 * 83 - 86",
    "79 * 93 - 55",
    "84 * 88 - 52",
    "89 * 94 - 85",
    "93 * 99 - 24",
)
