# RecMind: Large Language Model Powered Agent for Recommendation<br/>

A modular, clean PyTorch baseline and educational architectural framework inspired by the **RecMind** paper (*Findings of NAACL 2024*), evaluated on the **MovieLens 100K** benchmark.<br/>
<br/>
---<br/>
<br/>
## Paper Overview<br/>
<br/>
- **Title:** RecMind: Large Language Model Powered Agent For Recommendation<br/>
- **Authors:** Yancheng Wang, Ziyan Jiang, Zheng Chen, Fan Yang, Yingxue Zhou, Eunah Cho, Xing Fan, Yanbin Lu, Xiaojiang Huang, Yingzhen Yang<br/>
- **Venue:** Findings of the Association for Computational Linguistics: NAACL 2024 (Pages 4351–4364)<br/>
- **DOI:** [10.18653/v1/2024.findings-naacl.271](https://doi.org/10.18653/v1/2024.findings-naacl.271)<br/>
- **Paper Link:** [ACL Anthology](https://aclanthology.org/2024.findings-naacl.271/)<br/>
- **Core Concepts:** Autonomous LLM-powered agent framework for zero-shot and personalized recommendation, tool integration (retrieval, ranking, external tools), dynamic planning, memory mechanism, and the **Self-Inspiring** algorithm for iterative reasoning.<br/>
<br/>
> **Implementation Note:** This repository provides an educational, runnable neural baseline and agent scaffolding built in PyTorch to simulate planning, memory, and ranking dynamics on MovieLens 100K without requiring external proprietary LLM API access.<br/>
<br/>
---<br/>
<br/>
## Repository Structure<br/>
<br/>
RecMind/<br/>
├── data/<br/>
│   └── u.data                  # MovieLens 100K interactions (user, item, rating, timestamp)<br/>
├── checkpoints/<br/>
│   └── recmind_model.pt        # Saved PyTorch checkpoint<br/>
├── src/<br/>
│   ├── agent.py                # RecMind agent network & Self-Inspiring planning modules<br/>
│   ├── memory.py               # Memory management & user profile representation<br/>
│   ├── tools.py                # Simulated retrieval, ranking, and domain tools<br/>
│   └── train_eval.py           # Data ingestion, leave-one-out split, training, and evaluation<br/>
├── requirements.txt            # Project dependencies<br/>
├── .gitignore                  # Git tracking exclusions<br/>
└── README.md                   # Project documentation and benchmark results<br/>
<br/>
---<br/>
<br/>
## Methodology & Experimental Setup<br/>
<br/>
1. **Dataset:**<br/>
   - **MovieLens 100K:** 943 users, 1,682 items.<br/>
   - **Leave-One-Out (LOO) Split:** Chronological ordering per user.<br/>
- Training samples: 99,057<br/>
- Test samples: 943 (the most recent interaction per user)<br/>
2. **Preference Formulation:**<br/>
   - Ratings >= 3 are formulated as positive interactions (y = 1.0), optimized using nn.BCEWithLogitsLoss.<br/>
3. **Evaluation Protocol:**<br/>
   - Evaluated against 99 uniformly sampled negative/unobserved candidate items per user (1 target + 99 candidate negatives).<br/>
   - Metrics: **Hit@10** and **NDCG@10**.<br/>
<br/>
---<br/>
<br/>
## Experimental Results<br/>
<br/>
Trained on CPU across 5 epochs using Adam optimizer (lr = 0.001, batch size = 256):<br/>
<br/>
| Epoch | Training Loss | Hit@10 | NDCG@10 | Status |<br/>
| :---: | :---: | :---: | :---: | :---: |<br/>
| 01 | 0.4424 | 0.1633 | 0.0829 | In training |<br/>
| **02** | **0.3946** | **0.1792** | **0.0839** | **Best Performance** |<br/>
| 03 | 0.3744 | 0.1686 | 0.0815 | — |<br/>
| 04 | 0.3632 | 0.1633 | 0.0745 | — |<br/>
| 05 | 0.3555 | 0.1569 | 0.0707 | Final checkpoint |<br/>
<br/>
- **Best Metric:** Hit@10 reached **0.1792** and NDCG@10 reached **0.0839** at Epoch 2.<br/>
<br/>
---<br/>
<br/>
## Quickstart<br/>
<br/>
### 1. Installation<br/>
git clone https://github.com/osouli-reyhaneh/RecMind.git<br/>
cd RecMind<br/>
pip install -r requirements.txt<br/>
<br/>
### 2. Training and Evaluation<br/>
python src/train_eval.py<br/>
<br/>
Checkpoints will be saved to checkpoints/recmind_model.pt.<br/>
<br/>
---<br/>
<br/>
## Citation<br/>
<br/>
@inproceedings{wang-etal-2024-recmind,<br/>
title = "{R}ec{M}ind: Large Language Model Powered Agent For Recommendation",<br/>
author = "Wang, Yancheng  and<br/>
Jiang, Ziyan  and<br/>
Chen, Zheng  and<br/>
Yang, Fan  and<br/>
Zhou, Yingxue  and<br/>
Cho, Eunah  and<br/>
Fan, Xing  and<br/>
Lu, Yanbin  and<br/>
Huang, Xiaojiang  and<br/>
Yang, Yingzhen",<br/>
booktitle = "Findings of the Association for Computational Linguistics: NAACL 2024",<br/>
month = jun,<br/>
year = "2024",<br/>
address = "Mexico City, Mexico",<br/>
publisher = "Association for Computational Linguistics",<br/>
url = "https://aclanthology.org/2024.findings-naacl.271/",<br/>
doi = "10.18653/v1/2024.findings-naacl.271",<br/>
pages = "4351--4364"<br/>
}<br/>
<br/>
---<br/>
<br/>
##  Author<br/>
<br/>
- Reyhaneh Osouli<br/>
- PhD Student in Software Engineering<br/>
- GitHub: [osouli-reyhaneh](https://github.com/osouli-reyhaneh)<br/>
