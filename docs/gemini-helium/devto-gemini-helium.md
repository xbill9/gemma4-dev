---
title: "Gemini 4 Helium Against Neon, Hydrogen, Carbon, Argon, Flash and Gemma: Same Scores, Smallest Bill"
published: false
description: "Gemini 4 Helium through the Gemini API on GSM8K, BFCL and all 30 AIME 2025 problems, beside the seven Gemini and Gemma models measured before. It scores level with every Gemini 4 model, costs a quarter of Neon on short problems and a third on hard ones, and answers hard problems faster than Neon on every one."
tags: gemini, gemma, benchmark, ai
cover_image: https://raw.githubusercontent.com/xbill9/gemma4-dev/main/docs/gemini-helium/devto-cover.18d70813.jpg
---

This article provides a step by step measurement of Gemini 4 Helium through the Gemini API, with the seven models measured here before kept in the tables for reference: Gemma 4 26B and 31B, Gemini 3.5 Flash-Lite and 3.8 Flash, and Gemini 4 Hydrogen, Carbon, Argon and Neon. Every model answers the same questions through the same endpoint with the same scoring.

https://github.com/xbill9/gemma4-dev/tree/main/docs/gemini-helium

The short version: Helium scores level with every Gemini 4 model and costs the least of them. On hard problems it is faster than Neon and as fast as Hydrogen.

---

#### The Findings

**Accuracy.** On GSM8K Helium scored 0.9818, the same as Neon, and level with Hydrogen, Carbon, Argon and 3.8 Flash. On BFCL it scored 0.9650, level with every Gemini 4 model. On the 30 AIME 2025 problems it solved 29 at its lowest setting and 30 at high.

**Cost.** GSM8K and BFCL together cost $2.55 on Helium, against $5.02 on Hydrogen and $10.06 on Neon. On hard problems at the lowest setting Helium cost $0.0166 a problem, against $0.0256 for Hydrogen and $0.0512 for Neon in the same run. Helium was cheaper than both on all 30 problems.

**Speed.** With Helium, Hydrogen and Neon started at the same moment, Helium took a median 9.2 s per hard problem, Hydrogen 12.3 s and Neon 30.7 s. Helium was faster than Neon on all 30 problems and faster than Hydrogen on 15 of 30, so against Hydrogen speed is a tie.

**Thinking.** Helium has the same list price as Hydrogen and thinks less. At the lowest setting it thought on 368 of 1,319 GSM8K problems, where Hydrogen and Neon thought on every one. On AIME 2025 I, `medium` was the lowest of its five levels to solve all 15.

**What to do with it.**

- 🟢 Use Helium at its lowest setting as the default Gemini 4 model: level scores, lowest cost.
- 🟢 Use Helium at `high` in place of Neon at its lowest setting: 30 of 30 for 0.83 times the cost.
- ⚠️ Send Hydrogen, Carbon, Argon and Neon `low`. They now reject `none` with HTTP 400.
- ⚠️ Keep 3.8 Flash for the cheapest short math until its price doubles on 2027-01-01.

---

#### What Was Measured

| Model | Price in / out, per 1M tokens, 2026-12-18 | Lowest setting used |
| :--- | ---: | :--- |
| Gemma 4 31B, 26B | free tier | `minimal` |
| Gemini 3.5 Flash-Lite | $0.30 / $2.50 | `minimal` |
| Gemini 3.8 Flash | $0.75 / $3.75 | `none` |
| Gemini 4 Hydrogen | $1.50 / $7.50 | `none`, `low` |
| Gemini 4 Helium | $1.50 / $7.50 | `none` |
| Gemini 4 Carbon | $4.00 / $20.00 | `none` |
| Gemini 4 Argon | $4.00 / $20.00 | `none` |
| Gemini 4 Neon | $3.00 / $15.00 | `none`, `low` |

Output prices include thinking tokens. 3.8 Flash goes to $1.50 / $7.50 on 2027-01-01. Argon has no section on the pricing page on 2026-12-18 and is shown at its 2026-12-01 price. The API lists Helium as both `gemini-4-helium` and `gemini-helium`; the pricing page uses `gemini-helium`. Helium has a free tier; Carbon and Neon do not.

Three tests, each scored in code, temperature 0:

- **GSM8K**, 1,319 short math word problems, and **BFCL simple**, 400 function calls, at the lowest setting. Seven models ran together on 2026-11-14, Neon alone on 2026-11-19 and Helium alone on 2026-12-18, all with the same settings.
- **AIME 2025 I and II**, 30 competition problems, 32,768-token limit. Helium at `none` and `high`, Hydrogen and Neon at `low`, all four started at the same moment on 2026-12-18. The other models' rows are from 2026-11-15 and 2026-11-19.
- **AIME 2025 I** again for Helium at each of its five thinking levels, 2026-12-18.

Costs are the tokens each reply reported times the list price.

---

#### Step 1 — Short Problems: Level Scores, Lowest Gemini 4 Bill

| Model | GSM8K | BFCL | Both tasks | Thinks on, GSM8K |
| :--- | ---: | ---: | ---: | ---: |
| Gemma 4 31B | 0.9735 | 0.9675 | 🥇 free | 0 |
| Gemma 4 26B | 0.9742 | 0.9575 | 🥇 free | 0 |
| 3.5 Flash-Lite | 0.9629 | 0.9350 | $0.92 | 0 |
| 3.8 Flash | 0.9788 | 0.9400 | $1.81 | 1,293 |
| Gemini 4 Hydrogen | 0.9803 | 0.9550 | $5.02 | 1,319 |
| Gemini 4 Carbon | 0.9803 | 0.9600 | $8.03 | 268 |
| Gemini 4 Argon | 🥇 0.9841 | 0.9675 | $6.93 | 66 |
| Gemini 4 Neon | 0.9818 | 🥇 0.9750 | $10.06 | 1,319 |
| **Gemini 4 Helium** | 0.9818 | 0.9650 | **$2.55** | 368 |

Carbon and Argon are priced at $4 / $20, their price since 2026-12-01.

Helium's GSM8K score is ahead of both Gemma 4 models and Flash-Lite, and level with 3.8 Flash and every Gemini 4 model. Its BFCL score is ahead of Flash-Lite and level with the rest. Each comparison is an exact paired test by question (McNemar), and "ahead" means p < 0.05: against Gemma 4 31B p = 0.0074 and Gemma 4 26B p = 0.0309 on GSM8K, against Flash-Lite p = 0.0290 on BFCL. The closest call is BFCL against 3.8 Flash, 17 questions to 7, p = 0.0639.

Helium cost 0.25 times Neon, 0.32 times Carbon, 0.37 times Argon and 0.51 times Hydrogen for both tasks.

---

#### Step 2 — Hard Problems: 29 and 30 of 30

AIME 2025 I and II together, 30 problems:

| Model | Lowest setting | High setting | Cost per problem, lowest |
| :--- | ---: | ---: | ---: |
| Gemma 4 31B | 24 | 27 | 🥇 free |
| Gemma 4 26B | 21 | 23 | 🥇 free |
| 3.5 Flash-Lite | 18 | 24 | $0.0127 |
| 3.8 Flash | 27 | 29 | $0.0147 |
| Gemini 4 Hydrogen | 🥇 30 | 🥇 30 | $0.0256 |
| Gemini 4 Carbon | 🥇 30 | 🥇 30 | $0.0637 |
| Gemini 4 Argon | 🥇 30 | 🥇 30 | $0.0359 |
| Gemini 4 Neon | 🥇 30 | 🥇 30 | $0.0512 |
| **Gemini 4 Helium** | 29 | 🥇 30 | **$0.0166** |

Hydrogen and Neon are the 2026-12-18 rows at `low`. Carbon and Argon are their 2026-11 rows at 2026-12-01 prices.

Helium at its lowest setting missed one problem, AIME I-09, that Hydrogen and Neon solved; on 30 problems one miss could be chance (p = 1.000). At `high` it solved all 30.

---

#### Step 3 — Thinking Levels: Low or Medium Is Enough

Helium on AIME 2025 I at each of its five levels:

| Level | Right | Thinking per problem | Median s | Cost |
| :--- | ---: | ---: | ---: | ---: |
| `minimal` | 11 / 15 | 1,211 | 9.3 | $0.2732 |
| `low` | 14 / 15 | 1,638 | 9.7 | $0.2821 |
| `medium` | 🥇 15 / 15 | 3,260 | 13.8 | $0.4693 |
| `high` | 🥇 15 / 15 | 5,014 | 21.9 | $0.6652 |
| `xhigh` | 🥇 15 / 15 | 12,002 | 89.1 | $1.3834 |

`minimal` missed I-07, I-09, I-14 and I-15; `low` missed I-14. One problem separates `low` from `medium`, which could be chance (p = 1.000), so on these 15 problems `low` and `medium` are level. Above `medium` the score stays at 15 of 15 and the cost rises: `xhigh` cost 4.90 times `low`.

On all 30 problems `high` added one right answer over `none` (+1 / −0) for 2.54 times the cost.

---

#### Step 4 — Speed: Faster Than Neon, Level With Hydrogen

Median seconds per AIME 2025 problem, the four settings started at the same moment:

| Model, setting | Median s | Thinking per problem | Cost per problem |
| :--- | ---: | ---: | ---: |
| **Helium, `none`** | 🥇 **9.2** | 1,304 | 🥇 $0.0166 |
| Hydrogen, `low` | 12.3 | 2,396 | $0.0256 |
| Helium, `high` | 22.7 | 4,691 | $0.0423 |
| Neon, `low` | 30.7 | 2,451 | $0.0512 |

| Helium `none` against | Cost | Median time | Faster on |
| :--- | ---: | ---: | ---: |
| Hydrogen `low` | 0.65x | 0.75x | 15 of 30 |
| Neon `low` | 0.32x | 0.30x | 30 of 30 |

Helium was cheaper than both on every problem. It was faster than Neon on every problem; against Hydrogen it was faster on half, so the speed difference there could be chance. Helium at `high` still cost 0.83 times Neon at `low` and was faster on 23 of 30.

---

#### 🔎 Tip: Send `low`, Not `none`, to the Other Gemini 4 Models

On 2026-12-18 the endpoint answers `reasoning_effort: none` for Hydrogen, Carbon, Argon and Neon with:

```
HTTP 400: Thinking level MINIMAL is not supported for this model. Please retry with other thinking level.
```

On 2026-11-19 the same request was accepted and ran as `low`. Helium accepts `none`, `minimal`, `low`, `medium`, `high` and `xhigh`. Code that sends `none` to every model now fails on four of the five Gemini 4 models, so send `low` as the lowest setting there.

---

#### Compare and Contrast

| | Helium | Hydrogen | Argon | Carbon | Neon | 3.8 Flash |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Hard problems, lowest | 29 / 30 | 30 / 30 | 30 / 30 | 30 / 30 | 30 / 30 | 27 / 30 |
| Cost per hard problem, lowest | $0.0166 | $0.0256 | $0.0359 | $0.0637 | $0.0512 | 🥇 $0.0147 |
| Time per hard problem, same run | 🥇 9.2 s | 12.3 s | not in this run | not in this run | 30.7 s | not in this run |
| GSM8K + BFCL | $2.55 | $5.02 | $6.93 | $8.03 | $10.06 | 🥇 $1.81 |
| Thinks on GSM8K problems | 368 | 1,319 | 66 | 268 | 1,319 | 1,293 |
| Free tier | 🥇 yes | yes | no section on the page | no | no | yes |

---

#### So, Which One?

| Work | Use | Why, measured |
| :--- | :--- | :--- |
| General Gemini 4 work, cost first | Gemini 4 Helium, lowest | Level scores, $2.55 for both short tasks, $0.0166 per hard problem |
| Hard reasoning, every problem | Gemini 4 Helium, `medium` or `high` | 15 of 15 on AIME I from `medium`; 30 of 30 at `high` for 0.83x Neon |
| Hard reasoning, speed first | Helium or Hydrogen, lowest | 9.2 s and 12.3 s, a tie problem by problem |
| Function calling, best score | Neon, or Helium for less | 0.9750 at $10.06 for both tasks; Helium 0.9650 at $2.55 |
| Short math, lowest paid cost | 3.8 Flash, until 2027-01-01 | GSM8K 0.9788, $1.81 for both tasks |
| Free, private or offline | Gemma 4 31B | GSM8K 0.9735, BFCL 0.9675, free tier, or on your own GPU |

---

#### Summary

The goal of this article was to place Gemini 4 Helium beside the Gemini and Gemma models already measured, by score, cost and speed. The key to the solution was one scoring script, one endpoint and the same questions for every model, with Helium, Hydrogen and Neon started together for the speed check. The results were:

- 🟢 Helium scored level with every Gemini 4 model on GSM8K, BFCL and AIME 2025.
- 🟢 Helium cost 0.25 times Neon and 0.51 times Hydrogen on GSM8K and BFCL.
- 🟢 On hard problems Helium cost $0.0166 each, cheaper than Hydrogen and Neon on all 30.
- 🟢 Helium answered hard problems in a median 9.2 s, faster than Neon on all 30.
- 🟢 `medium` was the lowest Helium level to solve all 15 AIME I problems.
- ⚠️ Against Hydrogen, Helium's speed advantage could be chance (faster on 15 of 30).
- ⚠️ Hydrogen, Carbon, Argon and Neon now reject `none`; send `low`.
- ❌ These problems cannot rank the Gemini 4 models on accuracy.

Scope: one run per model and setting, temperature 0, through the Gemini API's OpenAI-compatible endpoint, at list prices on 2026-12-18 (Argon at its 2026-12-01 price). Helium's GSM8K and BFCL ran alone on 2026-12-18; the other models' ran on 2026-11-14 and 2026-11-19, so times on those tasks do not compare. AIME times compare only among Helium, Hydrogen and Neon, which ran together; Hydrogen and Neon ran at `low` because `none` is no longer accepted. Long agent work, coding, and tests harder than AIME 2025 were not measured.

The strategy for placing a new Gemini model by measured score, cost and speed was validated with an incremental step by step approach.

---

#### References

- [Evidence for this article](https://github.com/xbill9/gemma4-dev/tree/main/docs/gemini-helium/evidence)
- [Statistical audit of every comparison](https://github.com/xbill9/gemma4-dev/blob/main/docs/gemini-helium/evidence/audit_stats.txt)
- [Helium benchmark runs](https://github.com/xbill9/gemma4-dev/tree/main/gemini-api-google-helium4)
- [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- [Which Gemini Model Should You Use? Neon, Argon, Hydrogen, Carbon, Flash or Gemma. It Depends.](https://dev.to/gde/which-gemini-model-should-you-use-neon-argon-hydrogen-carbon-flash-or-gemma-it-depends-ano)
- [AIME 2025 problems (opencompass/AIME2025)](https://huggingface.co/datasets/opencompass/AIME2025)
- [gemma4-dev on GitHub](https://github.com/xbill9/gemma4-dev)

Hope you enjoyed it!
