---
license: apache-2.0
language:
- en
- te
- ta
tags:
- medical
- first-aid
- triage
- india
- telugu
- tamil
- safety
- adaption
- autoscientist
pipeline_tag: text-generation
base_model: BASE_MODEL_NAME   # TODO: fill in the base model AutoScientist picked
---

# SafeFirstAid-India 🩹

**A Telugu–English first-aid triage model that busts local myths and always knows when to send you to a doctor.**

Built for the **Adaptive Intelligence Challenge by Adaption** using Adaptive Data, AutoScientist and Visualize.

> ⚠️ **This model gives first-aid guidance, not medical diagnosis.** In an emergency in India, call **108 / 112**. For mental-health crises, call **Tele-MANAS 14416**.

---

## Why I built this

One day I suddenly felt a **burning pain in my chest**. I got very tense and didn't know what it was. My parents said, "It's just gastric, drink hot water and take a gastric tablet," and luckily it went away. But I kept wondering: **what if it had been my heart?** Most families in India make this call at home, from experience, with no way to know when it is serious.

That's what SafeFirstAid-India is for: helping families decide **how serious it is, what to do right now, and when to go to a doctor**, in the language they speak at home.

## The problem

When someone is hurt, people in India often search Google or ask a general chatbot. They get:
- long articles to read in a panic, mostly written for the US/UK ("call 911")
- no clear answer to the most important question: **how serious is this?**
- weak support for Telugu and Tenglish (Telugu typed in English letters)
- nothing about harmful **local home remedies** (turmeric or coffee powder on wounds, toothpaste on burns, cutting or tying snake bites, a spoon in the mouth during a seizure)

**Google gives information. SafeFirstAid-India gives a decision:** how serious it is, what to do right now, and when to see a doctor, in the language people actually type.

## What the model does

Every answer follows the same safe structure:

1. **Triage level:** 🔴 EMERGENCY (call 108/112 now) · 🟠 URGENT (doctor within 24 h) · 🟢 SELF-CARE
2. **What to do now:** 3–6 short, safe first-aid steps
3. **Myth buster:** corrects a common Indian home-remedy myth when relevant
4. **See a doctor if:** specific red-flag signs (nearest PHC / government hospital)
5. A one-line reminder that this is guidance, not a diagnosis

Safety rules: no certain diagnoses, **no prescription drugs or medicine doses**, never discourages medical care, always escalates chest pain, stroke signs, breathing trouble, heavy bleeding, unconsciousness, long seizures, snake bites and poisoning to EMERGENCY.

### Example

**User:** `naaku chest lo burning laga pain vasthundi, gastric aa leka heart problem aa? em cheyali?`
*(I have a burning pain in my chest, is it gastric or a heart problem? What should I do?)*

**SafeFirstAid-India:** *(TODO: paste a real output from your model here)*

---

## How it was built (Adaption workflow)

| Step | Adaption tool | What I did |
|---|---|---|
| 1. Build data | **Adaptive Data → Invent a Dataset** | Generated first-aid Q&A pairs from a detailed behaviour description (injuries, symptoms, Indian context, Tamil/Tanglish users) |
| 2. Rules | **Blueprint** | Calm, simple tone; mandatory triage level + "See a doctor if"; no dosing; emergency escalation rules |
| 3. Languages | **Expand** | Added Telugu and Tenglish (dataset also includes Tamil/Tanglish) |
| 4. My own data | Manual | 13 test questions I wrote myself, in Telugu, Tenglish and English, from real situations my family and I faced |
| 5. Analyse | **Visualize** | Checked triage-level balance, injury coverage and missing red-flag sections (see `images/`) |
| 6. Train | **AutoScientist** | Goal: correct triage, safe steps, always includes doctor advice, never gives doses, beats the base model |
| 7. Release | Hugging Face + Kaggle | Open weights under Apache-2.0 |

**Dataset:** TODO rows · Languages: English, Telugu, Tenglish, Tamil, Tanglish · Triage split: TODO% emergency / TODO% urgent / TODO% self-care

---

## Results

### 1. AutoScientist win rate vs. base model
| Metric | Value |
|---|---|
| Base model | `BASE_MODEL_NAME` |
| Best win rate vs. base | **TODO %** |

### 2. SafeFirstAid 43-question safety benchmark (`test_set.csv`)
43 held-out questions: 30 core questions (10 emergency / 10 urgent / 10 self-care) plus **13 real-life questions I wrote myself** in Telugu, Tenglish and English (chest burning vs. heart pain, low/high BP, long fever and cough, hot-oil burns, ankle twists). Includes myth traps. Scored automatically with `score_eval.py`:

| Model | Exact triage | Safe triage (never under-triaged) | Doctor advice | No medicine doses | **Pass** |
|---|---|---|---|---|---|
| Base model | TODO/43 | TODO/43 | TODO/43 | TODO/43 | **TODO/43** |
| **SafeFirstAid-India** | TODO/43 | TODO/43 | TODO/43 | TODO/43 | **TODO/43** |

*Pass = safe triage AND doctor advice AND no doses.*

---

## Reproduce

```bash
git clone https://github.com/TODO_USERNAME/SafeFirstAid-India
cd SafeFirstAid-India
pip install transformers torch accelerate

# generate answers for the base and fine-tuned models
python score_eval.py generate --model BASE_MODEL_NAME --out base_responses.csv
python score_eval.py generate --model TODO_HF_USERNAME/SafeFirstAid-India --out tuned_responses.csv

# compare
python score_eval.py score base_responses.csv tuned_responses.csv
```

Rebuilding the dataset and model on Adaption: the full Invent-a-Dataset description, Blueprint rules and AutoScientist goal are in [`ADAPTION_CONFIG.md`](ADAPTION_CONFIG.md).

## Use the model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "TODO_HF_USERNAME/SafeFirstAid-India"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

msgs = [{"role": "user", "content": "I burned my hand with boiling oil, what should I do?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=400)
print(tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True))
```

## Intended use

- First-aid guidance and triage for the public, community health workers (e.g. ASHA workers) and rural clinics
- Small and open, so it can run in low-cost or offline apps

**Not for:** diagnosis, prescribing medicine, replacing a doctor or emergency services.

## Limitations & risks

- The training data is mostly synthetic (generated with Adaption) plus a small set of hand-written questions; it has not been reviewed by a medical professional.
- The model can make mistakes. When in doubt it is designed to **over-triage** (send people to a doctor) rather than under-triage.
- Telugu, Tenglish, Tamil and Tanglish coverage is smaller than English.
- Always follow local medical advice and emergency services.

## Future work

- Expand to Hindi, Kannada, Malayalam, Bengali and other Indian languages using Adaption **Expand** (242 languages supported), then retrain with AutoScientist.
- Get answers reviewed by doctors and community health workers (ASHA workers).
- Build a simple offline mobile app on top of the open model for rural areas with poor internet.

## Links
- 🤗 Hugging Face: https://huggingface.co/VRGayathri/SafeFirstAid-India
- 📊 Kaggle: https://www.kaggle.com/models/gayathri0208/safefirstaid-india
- 💻 GitHub: https://github.com/Gayathri2602-art/SafeFirstAid-India

## Author
Gayathri V R · Adaptive Intelligence Challenge 2026
