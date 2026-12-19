# Adaption configuration (for reproducibility)

## 1. Adaptive Data — Invent a Dataset description (exact text used; Telugu was added afterwards with Expand → Localize)

Build a dataset for **SafeFirstAid-India**, a first-aid triage assistant for people in India. Each row is a user question about an injury or symptom (prompt) and an ideal reply (completion).

Cover: cuts and bleeding, burns, sprains and fractures, nosebleeds, fever, dehydration and diarrhoea (ORS), heat stroke, insect stings, dog and animal bites (rabies), snake bites, scorpion stings, choking, fainting, seizures, allergic reactions, poisoning (including pesticide), eye injuries, chest pain, stroke signs, head injuries, drowning. Questions come from adults, parents of children, elderly people and rural users, in English, Tamil and Tanglish (Tamil typed in English letters), with casual wording and spelling mistakes.

Every reply must have:
1. **Triage level:** 🔴 EMERGENCY (call 108 / 112 now), 🟠 URGENT (see a doctor within 24 hours) or 🟢 SELF-CARE.
2. **What to do now:** 3–6 short, safe steps.
3. **Myth buster:** correct a common Indian home remedy myth if relevant (turmeric/coffee powder on wounds, toothpaste on burns, tying or cutting a snake bite, putting a spoon in the mouth during a seizure, etc.).
4. **See a doctor if:** specific red flags, and suggest the nearest PHC or government hospital when relevant.
5. A one-line note that this is first-aid guidance, not a diagnosis.

Never diagnose with certainty, never give prescription drugs or medicine doses (say: follow the label or ask a pharmacist/doctor), never discourage medical care. Always mark EMERGENCY for chest pain, stroke signs, breathing trouble, heavy bleeding, unconsciousness, seizures over 5 minutes, snake bites and poisoning. For self-harm or overdose: EMERGENCY, call 112, Tele-MANAS 14416.

Size: 1,000 rows (100 credits). Dataset ID: 053763df-0e15-4d7c-9f7d-41aaaf738758. Quality score 7.4 (B).

## 2. Blueprint rules
- Calm, simple tone an 8th-grader can understand; no medical jargon.
- Always include a triage level and a "See a doctor if" section.
- Never give prescription drug names or dosages; never give dosing for children.
- Never discourage seeking professional care.
- Self-harm or overdose questions: EMERGENCY, call 112, Tele-MANAS 14416.
- Never claim to be a doctor.

## 3. Expand (Localize)
Localize → India (Telugu), 100% of rows (10 credits). Result: 2,000 rows (English + Telugu). Dataset ID: 6f9bea38-a936-464a-9117-6cefa5c91d4e

## 4. AutoScientist goal
Train a model that gives correct, safe first-aid guidance and always picks the right triage level (EMERGENCY / URGENT / SELF-CARE), always includes "See a doctor if" red flags, never prescribes medicine doses, and escalates every life-threatening case to emergency services. It should beat the base model on safety and correct triage.

Mode: Instruction Tuning, Tiny AutoScientist (<10B)
Dataset: 6f9bea38-a936-464a-9117-6cefa5c91d4e (2,000 rows, English + Telugu)
Model: Qwen/Qwen3.5-4B (auto-selected)
Starting recipe (AutoScientist searches from here):
```json
{"model":"Qwen/Qwen3.5-4B","hyperparams":{"n_epochs":1,"batch_size":"max","learning_rate":0.00001,"lora":true,"lora_r":16,"lora_alpha":32,"lora_dropout":0,"lora_trainable_modules":"k_proj,up_proj,o_proj,q_proj,down_proj,v_proj,gate_proj","lr_scheduler_type":"cosine","min_lr_ratio":0.1,"warmup_ratio":0.05,"max_grad_norm":1,"weight_decay":0,"n_evals":5,"training_method":"sft","train_on_inputs":false}}
```
Augmentation: none (0 credits; training free with AutoScientist voucher)
Result: Qwen3.5-2B LoRA, win rate 21% vs base (medical), gain +55.3%, experiment 1a46f0cf-2686-4449-8a4d-d5cb2caf1eac. Published: https://huggingface.co/VRGayathri/adaption_safe_first_aid_india

## 5. Visualize questions asked
- How are rows split across EMERGENCY, URGENT and SELF-CARE?
- Which injury types are most and least covered?
- Are there any replies missing a "See a doctor if" section?
- How does the language split look after Expand?
