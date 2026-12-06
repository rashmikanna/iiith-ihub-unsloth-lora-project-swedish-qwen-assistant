# Building a Natural Swedish AI Assistant with Qwen2.5 & LoRA

This project bridges the gap between rigid machine translation and natural human conversation. Most open language models can technically answer in Swedish, but the result often reads like a literal translation from English: stiff phrasing, odd word choices and grammar slips. By fine-tuning Qwen2.5 with LoRA via the **Unsloth** framework, the assistant learns to handle Swedish instructions with natural phrasing and cultural context instead, all trained efficiently on a single free-tier GPU. The same adapter is trained on both the base and the instruction-tuned model, and evaluated on whether it improves the Swedish without losing reasoning ability.

**Author:** Rashmi Kanna

## Why Swedish?

With around 10 million speakers, Swedish makes up a tiny share of the pretraining data of a model like Qwen2.5, which is dominated by Chinese and English. That makes it a good test of how much a small, cheap adapter can improve a model's Swedish, and whether it costs the model other skills such as reasoning. There is also a large, openly available Swedish instruction dataset to train on.

## Key results

- **Validation loss dropped for both models** on 1,000 held-out examples: Base 0.878 → 0.727 (**−17.2%**), Instruct 0.970 → 0.730 (**−24.8%**).
- **Reasoning was preserved:** on 20 Swedish maths word problems, Base scored 16/20 before and after fine-tuning; Instruct scored 19/20 before and 18/20 after.
- **The Instruct model is the better starting point:** both Instruct versions (18–19/20) outperformed both Base versions (16/20) on reasoning.
- **The adapter made Instruct's Swedish read better:** in a blind evaluation by two independent judges, Instruct+LoRA scored higher than Instruct on fluency (2.75 vs 2.33), grammar (2.79 vs 2.38) and idiomaticity (2.58 vs 2.29). Both judges agreed on this.
- **Cheap to train:** 0.53% of weights trainable, about 2,400 training examples per run, on a single Tesla T4.

## Approach

| Setting | Value |
| :--- | :--- |
| Models | `unsloth/Qwen2.5-7B-bnb-4bit` and `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` |
| Method | QLoRA on 4-bit weights, r=16, α=32, all attention and MLP projections |
| Trainable parameters | 40,370,176 of 7,655,986,688 (0.53%) |
| Dataset | `nicher92/magpie_llama70b_200k_filtered_swedish`: shuffled 20,000-example subset, 5% held out for validation |
| Prompt format | Swedish Alpaca template for Base, Qwen chat template for Instruct |
| Loss | Response tokens only (prompt masked, verified in the notebook) |
| Training | 300 steps, effective batch size 8 (≈2,400 examples, 13% of one epoch) |
| Optimizer | AdamW 8-bit, learning rate 2 × 10⁻⁴, linear schedule, 5 warmup steps |
| Hardware | Single NVIDIA Tesla T4 (16 GB), Google Colab |
| Framework | Unsloth + Hugging Face TRL |

## Systems compared

| System | Description |
| :--- | :--- |
| **Base** | `Qwen2.5-7B`, before fine-tuning |
| **Base+LoRA** | Base + Swedish adapter |
| **Instruct** | `Qwen2.5-7B-Instruct`, before fine-tuning |
| **Instruct+LoRA** | Instruct + Swedish adapter |

## Training

![Training and validation loss](results/loss_curves.png)

| Run | Validation loss before | Validation loss after | Change | Training time |
| :--- | ---: | ---: | ---: | ---: |
| Base+LoRA | 0.878 | 0.727 | −17.2% | not timed (resumed across sessions) |
| Instruct+LoRA | 0.970 | 0.730 | −24.8% | 78.8 minutes |

Validation loss fell steadily for both runs with no sign of overfitting. The two models use different prompt formats, so each run is best read against its own starting point.

## Reasoning

20 short Swedish maths word problems with known answers (arithmetic, percentages, simple equations, unit conversion and trick questions). The final number in each answer is checked automatically.

![Reasoning accuracy](results/reasoning_accuracy.png)

| System | Correct | Accuracy |
| :--- | ---: | ---: |
| Base | 16/20 | 80% |
| Base+LoRA | 16/20 | 80% |
| Instruct | 19/20 | 95% |
| Instruct+LoRA | 18/20 | 90% |

The models fail different questions: both LoRA versions solved a word problem (10 animals, 28 legs) that both original models got wrong. Every answer is in `results/math_results.csv`.

## Open-ended Swedish prompts

All four systems answered the same 12 Swedish prompts, covering instructions, colloquial requests, creative writing and reasoning. Answers were shuffled and anonymised, then scored blind (1–5) by two LLM judges (Claude and ChatGPT) for fluency, grammar, idiomaticity and helpfulness. The table shows the average of both judges. All answers are in `results/eval_outputs.csv`.

| System | Fluency | Grammar | Idiomaticity | Helpfulness | **Overall** | Prompts won |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 2.75 | 2.92 | 2.62 | 2.62 | **2.73** | 4.9 |
| Base+LoRA | 2.42 | 2.58 | 2.33 | 2.25 | **2.40** | 1.1 |
| Instruct | 2.33 | 2.38 | 2.29 | 3.04 | **2.51** | 2.9 |
| Instruct+LoRA | 2.75 | 2.79 | 2.58 | 2.79 | **2.73** | 3.1 |

The two judges scored the systems consistently (correlation r = 0.81) and agreed on the best answer for 58% of prompts. Scored separately, ChatGPT rated Instruct+LoRA highest overall (2.75), while Claude rated Base highest (2.94).

![Judge scores by criterion](results/judge_scores_by_criterion.png)

What the scores show:
- **Instruct+LoRA writes better Swedish than Instruct.** Both judges scored it higher on all three language criteria, which is the core goal of the project. Instruct kept a slight edge on helpfulness.
- **Base+LoRA did not improve on Base.** The adapter on the base model scored lower on every criterion.
- **Base and Instruct+LoRA tied for the highest overall score (2.73).** Base's score is helped by its much shorter answers: a short answer has fewer chances to contain errors, so this likely reflects length more than quality.
- **No model writes natural Swedish yet.** All averages are between 2.4 and 2.8 out of 5, and both judges noted frequent vocabulary and grammar errors in every system.

![Answer length](results/answer_length.png)

## Findings

- On the Instruct model, a small LoRA adapter measurably improved the quality of the Swedish (fluency, grammar and idiomaticity), at very low cost.
- The same adapter on the base model did not improve its Swedish in the blind evaluation, even though its validation loss fell.
- Swedish fine-tuning did not meaningfully hurt reasoning on either model.
- For a Swedish assistant that also needs to reason, starting from the instruction-tuned model works better than starting from the base model.
- Aggressive repetition settings at decoding time (`no_repeat_ngram_size=3`) caused misspellings such as *nätverk → nätwerk, nätvärket*, because normal Swedish repeats short phrases constantly. Plain greedy decoding with a mild repetition penalty avoids this.

## Conclusion

This project shows that a small LoRA adapter, trained on about 2,400 examples on a single free-tier GPU, can improve how a 7-billion-parameter model writes Swedish. Validation loss fell by 17–25% on held-out data for both models, but the blind evaluation showed that the real improvement depends on the starting point. On the instruction-tuned model, the adapter made the Swedish more fluent, more grammatical and more idiomatic, while reasoning stayed essentially intact (19/20 before, 18/20 after on Swedish maths problems). On the base model, the adapter lowered the loss but did not make the answers better. The practical conclusion is that, for a Swedish assistant, fine-tuning the instruction-tuned model is the right approach. The result is a clear step in the right direction rather than a finished product: every model still makes frequent grammar and vocabulary mistakes, and the evaluation is small, but it demonstrates that a large multilingual model can be adapted to a lower-resource language cheaply and without losing the skills it already had.

## Limitations

- **Small evaluation:** 12 open-ended prompts scored by two LLM judges rather than native speakers, plus 20 maths problems. A sanity check, not a full benchmark.
- **Length affects the judge scores:** shorter answers contain fewer errors, which favours the Base model's brief replies.
- **Small training budget:** about 2,400 examples per run, a fraction of one epoch.
- **Remaining errors:** all models still make occasional grammar mistakes and factual errors.
- **Synthetic training data:** the dataset was generated by Llama-3-70B, so it may carry that model's phrasing and errors.

## How to run

1. Open `qwen2_5_swedish_finetuning.ipynb` in Google Colab and select a T4 GPU (*Runtime → Change runtime type*).
2. *Runtime → Run all*. Checkpoints, adapters and results are saved to Google Drive, and finished training runs are skipped if the session restarts.
3. To chat with the model, set `RUN_INTERACTIVE = True` in the configuration cell and run the interactive chat cell. Type `exit` to stop.

## Repository structure

```
├── README.md
├── qwen2_5_swedish_finetuning.ipynb
└── results/
    ├── loss_curves.png, reasoning_accuracy.png, answer_length.png, judge_scores_*.png
    ├── eval_outputs.csv        # all answers to the open-ended prompts
    ├── math_results.csv        # all maths answers, marked correct/incorrect
    └── *.json                  # saved metrics
```

## Future improvements

- Score the answers with native Swedish speakers.
- Evaluate on an established Swedish benchmark such as ScandEval.
- Train for longer (validation loss was still falling at 300 steps).
- Add reasoning-focused examples to the training data.
