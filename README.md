# Classification and Fraud Detection for Sensitive Documents

Machine learning model that detects tampered identity documents (passports, driver's licenses, and national IDs) using forensic image features. Built for **Verizon** through the **Break Through Tech AI Studio** (Fall 2026).

---

## 👥 Team Members

| Name | GitHub Handle | Contribution |
|---|---|---|
| Yuting Wu | [@yuting-0](https://github.com/yuting-0) | [Data extraction and preprocessing, fake generation (tampering and evenly applied noise), base models, final classifier notebook and documentation] |
| Drashti Shah | [@Dshah1003](https://github.com/Dshah1003) | [e.g., feature engineering, model comparison, evaluation, documentation] |
| Kasish Jain | [@KASISHJAIN](https://github.com/KASISHJAIN) | [AI agent: LangChain + local Ollama LLM calling the classifier tool, three-outcome thresholds (approve / human review / reject), conversation memory, Streamlit GUI] |

---

## 🎯 Project Highlights

- Built a binary classifier that separates genuine from tampered identity documents. The IDNet Kaggle sample contains only genuine images, so we generated the tampered versions ourselves with five tampering methods
- Engineered **295 forensic image features** in 8 groups (HOG/LBP texture, error level analysis, noise, color, JPEG block grid, copy-move)
- Compared **13 models**; **LightGBM** performed best, with **94.5% 5-fold cross-validation accuracy**
- Final result on 240 held-out test images, LightGBM at a 0.2 cutoff: **94.6% accuracy, 94.2% recall, 95.0% precision, ROC-AUC 0.99**. It caught 113 of 120 fakes and flagged 6 of 120 genuine documents
- Lowering the cutoff from 0.5 to 0.2 (chosen on development data) cut missed fakes from 14 to 7. High recall on fakes matters most for an identity-verification use case

---

## 🏗️ Project Overview

**Program:** This project is part of the Break Through Tech AI Program's AI Studio, where student teams solve a real business problem for a host company.

**Host company:** Verizon

**Objective:** Identity verification systems have to detect forged or edited documents. Our goal is to build a model that classifies a document image as genuine or tampered.

**Scope (milestones):**
1. Binary classification: genuine vs. tampered (September)
2. An autonomous AI agent built around the classifier (October)
3. Multi-class classification of the tampering type (November): not completed; listed under recommendations

**Impact:** For a telecom company like Verizon, fraudulent identity documents are used to open new accounts and order devices. Automated screening reduces manual review, speeds up legitimate sign-ups, and routes uncertain cases to a person.

---

## 📊 Data Exploration

**Dataset:** IDNet, a synthetic identity document dataset for fraud detection (we used the Kaggle mirror, linked under References).
- The Kaggle mirror contains only part of the full dataset: West Virginia driver's licenses, Russian national IDs and Greek passports
- **Source sample:** 600 genuine images (200 per document type). We generated one genuine copy and one tampered copy from each source, so the working set is **1,200 images** (600 genuine, 600 tampered)
- **Tampering methods (5, 120 each):** local rotation, partial blur, copy-move, splice, text overwrite

**Preprocessing:**
- Noise (Gaussian or Poisson) is added to every image, and a genuine image and its fake get identical noise, so noise can't be a clue. An earlier version noised only the fakes and the model learned "noisy means fake"
- Edits other than blur are JPEG-recompressed with a small brightness shift and soft edges
- Every 5th source is held out as a test set before fakes are made (240 test images). The other 960 form 5 cross-validation folds, with a source's genuine and fake images always in the same fold

**Challenges:**
- **Partial dataset:** the Kaggle mirror had only part of IDNet, so we found data several ways and focused on three document types
- **No real forgeries:** we wrote our own generator with five tampering methods and kept each image with its fake together in testing
- **Overfitting and real uploads:** blur and noise made the model overfit, and clean uploads were flagged until they were prepared like the training images
- **AI agent, who decides?:** a local LLM could not be trusted to approve or reject, so score thresholds in code decide and the LLM only explains

**EDA insights:**
- The three document types differ in format: driver's licenses are PNG, national IDs and passports are JPEG. JPEG-based features (ELA, JPEG grid) carry less signal on PNG images
- Document types are perfectly balanced at 200 each, and the tampering methods at 120 each, so no class weighting was needed
- The same generated face photo appears on several documents, so we checked that face reuse doesn't inflate results

**Figure 1.** Genuine samples: a West Virginia driver's license, a Russian national ID and a Greek passport.
![Genuine samples from each document type](images/sample_documents.png)

**Figure 2.** A genuine image (left) next to its tampered copy (right) for the five tampering methods. The edits are blended with soft edges, so they are hard to see by eye.
![Genuine vs tampered, by tampering method](images/tampering_methods.png)

---

## 🧠 Model Development

**Features:** 295 handcrafted forensic features in 8 groups:
- HOG and LBP texture features (160 LBP histogram bins plus distance statistics)
- Error level analysis (ELA) at two JPEG qualities, on 8x8 and 16x16 grids
- Noise residuals, sharpness, LAB color statistics
- JPEG block-grid and ORB copy-move features

**Models compared (13):** LightGBM, Gradient Boosting, XGBoost, LDA, AdaBoost, Logistic Regression, MLP, Random Forest, Decision Tree, Extra Trees, SVM, KNN, Naive Bayes

**Training setup:**
- 5-fold cross-validation on the 960 development images, plus a held-out 240-image test set
- Metrics: accuracy, precision, recall, F1 and ROC-AUC, with a focus on **recall for the tampered class**
- The 0.2 cutoff was chosen on out-of-fold development predictions as the highest cutoff that misses at most 6% of fakes

**Why these choices:**
- **Handcrafted forensic features instead of a CNN:** with 600 source images, a neural network would likely overfit, and features such as ELA and noise residuals target the traces editing leaves behind and are easy to explain
- **Gradient-boosted trees (LightGBM):** best CV accuracy of the 13 models, fast to train, and works well on 295 tabular features
- **Grouped folds and a held-out test set:** a source's genuine and fake images stay in the same fold so the model can't match a fake to its own original
- **Cutoff chosen on development data only:** the test set is used once, for the final numbers

---

## 📈 Results & Key Findings

All 13 models at the default 0.5 cutoff (top 5 shown; the full table is in section 8 of the notebook):

| Model | CV Accuracy | Test Accuracy | Test Recall (Tampered) | Missed fakes |
|---|---|---|---|---|
| **LightGBM** | **94.5%** | 93.3% | 88.3% | 14 |
| Gradient Boosting | 94.4% | 91.7% | 85.0% | 18 |
| XGBoost | 93.8% | 91.7% | 85.8% | 17 |
| LDA | 92.5% | 90.8% | 83.3% | 20 |
| AdaBoost | 91.8% | 89.2% | 80.0% | 24 |

**Final model: LightGBM at the 0.2 cutoff (240 held-out test images)**

| Cutoff | Accuracy | Recall | Precision | Missed fakes | False alarms |
|---|---|---|---|---|---|
| 0.5 (default) | 93.3% | 88.3% | 98.1% | 14 | 2 |
| **0.2 (final)** | **94.6%** | **94.2%** | **95.0%** | **7** | **6** |

ROC-AUC is 0.99. At 0.2 the confusion matrix is 114 genuine passed, 6 false alarms, 7 missed fakes, 113 fakes caught.

**Key findings:**
- LightGBM gave the best CV accuracy. Accuracy stays about the same at both cutoffs. Lowering the cutoff catches more fakes at the cost of a few more false alarms
- Error-level-analysis (ELA) statistics dominate: 7 of the top 8 features are ELA, and the top 8 features carry 53% of the model's importance. LBP texture and noise features follow
- CV accuracy is flat (about 94%) from the top 30 features to all 295
- Partial blur is always caught; splice on driver's licenses is the hardest case (69% in CV)
- Face photos are reused across documents; grouping folds by face did not lower scores (0.949 vs 0.945)

![Confusion matrix](images/confusion_matrix.png)
![Feature importance](images/feature_importance.png)

---

## 💬 Discussion and Reflection

**What worked**
- Applying noise evenly to genuine and fake images removed a shortcut the model had learned
- Boosted trees on ELA-based features gave the best results, and top-30 features did as well as all 295
- Choosing the cutoff on development data cut missed fakes from 14 to 7 on the test set

**What didn't**
- An earlier version added noise only to fakes, and the model learned "noisy means fake"
- Lowering the cutoff for all 13 models was unfair: it was tuned for LightGBM, and other models' scores sit on different scales
- A local LLM could not be trusted to approve or reject, so thresholds in code make the decision
- Clean uploads were flagged until they were prepared like the training images

**Why:** the fakes are synthetic and are recompressed during generation, so some of the model's strength comes from how the generator works. Real forgeries may look different.

---

## 👩🏽‍💻 Setup and Installation

**Requirements:** Google Colab. The classifier notebook installs `opencv-python==5.1.0`, `scikit-learn==1.6.1` and `lightgbm==4.6.0` in its first cell.

**Getting the data:** download the IDNet sample from Kaggle (link under References). `notebooks/600-samples-wv-rus-grc.ipynb` extracts the 600-image sample used here.

**Run the project:**
1. Run `notebooks/600-samples-wv-rus-grc.ipynb` on Kaggle to create the sample
2. Open `notebooks/binary_classification.ipynb` in Colab and upload the sample zip as `raw_sample.zip`
3. Run all cells from top to bottom
4. To try your own image, run section 9 and pass the image path to `predict_image`

**To get the code locally (optional):**
```bash
git clone https://github.com/Break-Through-Tech/Telecom-2B-classification-and-fraud-detection-for-sensitive-documents.git
cd Telecom-2B-classification-and-fraud-detection-for-sensitive-documents
pip install -r requirements.txt
```

---

## 🔑 Code Highlights

`notebooks/binary_classification.ipynb` (Colab):
- `make_fake(img, donor, kind)`: creates one tampered copy using `rotation_tamper`, `blur_partial`, `copy_move`, `splice` or `text_tamper`
- `apply_capture_variation(image, source_id, seed)`: adds Gaussian or Poisson noise, seeded from the image so a genuine image and its fake get identical noise
- `extract_features(path)`: computes the 295 features (ELA, LBP/HOG, noise, color, JPEG grid, copy-move)
- Section 7: trains the 13 models. Section 8: evaluates them and picks the cutoff (8.9). Section 9: demo. Section 10: exports the model bundle for the agent
- `predict_image(path)`: classifies an uploaded image (section 9)

`notebooks/600-samples-wv-rus-grc.ipynb`: extracts the 600-image sample from the Kaggle dataset.

`ai_agent/fraud_model_v2.joblib`: the exported LightGBM model, with its 0.2 cutoff and the agent's approve (0.057) and reject (0.718) thresholds.

---

## 📁 Repository Structure

```
├── ai_agent/            # model bundle (fraud_model_v2.joblib) for the AI agent
├── data/
├── notebooks/
│   ├── 600-samples-wv-rus-grc.ipynb   # extracts the 600-image sample
│   └── binary_classification.ipynb    # final binary classifier
├── requirements.txt
└── README.md
```

---

## 🚀 Next Steps

**Limitations:**
- **Synthetic fakes only:** results measure detection of our five editing methods, not real forgeries made with other tools
- **Small test set:** 240 test images (24 fakes per tampering method), so small differences between models aren't meaningful
- **Three document types from one dataset:** performance on other countries, states, or photographed or scanned documents is unknown
- **Noise is added before the edit:** if noise were added after tampering, as when a printed document is photographed again, earlier experiments showed accuracy falling to about 66%
- **Harder edit types:** copy-move and splice (especially on driver's licenses) are caught least often
- **Reused faces:** the same generated face appears on several documents, but face-grouped cross-validation did not score lower
- **Scores aren't calibrated:** a fake score of 0.8 doesn't mean an 80% chance of fraud
- **The 0.2 cutoff trades missed fakes for false alarms:** the 6% miss-rate target used to pick it is a business judgment

**Recommendations:**
1. Train on clean and noisy images, so real uploads work without extra preparation
2. Add a multi-class classifier that names the type of edit, not just fake or genuine
3. Use more data and stronger features: grow past 1,200 images and target pasted edits like copy-move and splice
4. Test on real forged documents: add more countries and document types, and pilot with human review
5. Upgrade the AI agent: two LLM calls (one picks the classifier, one explains), and long-term memory with manager and client views

---

## 📝 License

This project is licensed under the [MIT License](LICENSE). [Confirm with the Challenge Advisor]

---

## 📄 References

- [IDNet dataset on Kaggle](https://www.kaggle.com/datasets/chitreshkr/idnet-identity-document-analysis): the partial copy provided in the challenge overview. Our 600-image sample was taken from it.

---

## 🙏 Acknowledgements

Thanks to our Challenge Advisor, our AI Studio Coach, the Verizon team and Break Through Tech for their support.
