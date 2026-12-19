# HackCulture submission — text to paste

## Title
SafeFirstAid-India: a Telugu–English first-aid triage model that busts local myths and always knows when to send you to a doctor

## Idea description
When someone is hurt, most people in India search Google or ask a general chatbot. They get long, US-centric articles ("call 911"), no clear answer to "how serious is this?", weak understanding of Telugu or Tenglish, and nothing about dangerous home remedies like turmeric on wounds, toothpaste on burns or cutting a snake bite.

SafeFirstAid-India is a small, open-weights model adapted with Adaption to give a decision, not just information. Every answer states a triage level (🔴 EMERGENCY – call 108/112, 🟠 URGENT – see a doctor within 24 h, 🟢 SELF-CARE), lists safe first-aid steps, busts the relevant local myth, and always says when to see a doctor. It never diagnoses or gives medicine doses, and it escalates life-threatening cases to emergency services.

**How I built it on Adaption:**
- **Adaptive Data (Invent a Dataset + Blueprint + Expand):** generated a 1,000-row first-aid dataset for Indian users (quality score 7.4/B) covering 20+ injury and symptom types with tone and safety rules, in English, then used **Expand → Localize (India, Telugu)** to add a culturally adapted Telugu version of every row (2,000 rows total). I also wrote 13 test questions myself from real situations my family faced, like chest burning that my parents assumed was gastric.
- **Visualize:** found 100% of rows have a clear triage level (57% emergency / 31% urgent / 12% self-care) and mapped the most common Indian first-aid myths the data corrects (oil/ghee on burns, expired medicine, turmeric paste, toothpaste).
- **AutoScientist:** fine-tuned Qwen3.5-2B (LoRA) with AutoScientist, including 19,000 augmentation rows; win rate vs. base model 21%, gain +55.3%. A Telugu training run is in progress; win rate vs. base model 21%, AutoScientist gain +55.3%.
- **Evaluation:** a 43-question held-out safety benchmark (30 core + 13 written by me in Telugu/Tenglish, including myth traps), with an open, automatic scoring script (triage correctness, never under-triaging, doctor advice, no medicine doses) so anyone can reproduce the base vs. fine-tuned comparison.
- **Release:** open weights on Hugging Face and Kaggle with a model card, dataset config and reproducible evaluation.

**Impact:** an open, small model that can power low-cost or offline first-aid apps for families, ASHA workers and rural clinics, where fast, correct triage in the local language can save lives.

## Links
- Hugging Face model: https://huggingface.co/VRGayathri/adaption_safe_first_aid_india
- Kaggle model: https://www.kaggle.com/models/gayathri0208/adaption_safe-b0a2138e-0d1a-4518-ad4e-2f9825191f38
- GitHub repository: https://github.com/Gayathri2602-art/SafeFirstAid-India
- Supporting resources: screenshots in the GitHub repo `images/` folder (Adaption dataset quality, Visualize charts, Telugu rows, AutoScientist result)

---

## Final checklist before clicking Submit
- [ ] Hugging Face model page is **public** and shows the model card
- [ ] Kaggle model is **public**
- [ ] GitHub repo is **public** with README.md, ADAPTION_CONFIG.md, test_set.csv, score_eval.py, images/
- [ ] All TODOs replaced with real numbers and links
- [ ] Visualize and AutoScientist screenshots added to images/
- [ ] Submitted before 11:59 PM IST (submissions can't be edited afterwards)
