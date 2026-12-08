# Enhancing Lightweight Criminal Legal QA: RAG with Fine-Tuned Embeddings and Open-Source SLM

**Research Project: Retrieval-Augmented Generation for Indonesian Criminal Law Question Answering**

## 1. Overview

This research investigates the development of a lightweight Retrieval-Augmented Generation (RAG) framework for Indonesian criminal law question answering (QA).

The proposed approach combines domain-specific fine-tuned embedding models with open-source Small Language Models (SLMs) to improve the retrieval and generation capabilities of legal QA systems while maintaining computational efficiency.

The primary focus is to improve the ability of RAG systems to retrieve relevant legal provisions and generate contextually grounded answers based on Indonesian criminal law documents.

The research explores the following components:

- **Fine-Tuned Embeddings:** Domain-adapted embedding models designed to improve semantic retrieval of Indonesian criminal law provisions.
- **Retrieval Mechanism:** Dense and hybrid retrieval approaches for identifying relevant legal documents.
- **Open-Source SLM:** Lightweight language models for generating answers based on retrieved legal contexts.
- **RAG Evaluation:** Evaluation of retrieval and generation performance using information retrieval metrics and RAGAS.

## 2. Research Objectives

The main objectives of this research are:

1. Develop a domain-specific embedding model for Indonesian criminal law retrieval.
2. Investigate the effectiveness of fine-tuned embeddings compared with general-purpose embedding models.
3. Evaluate dense and hybrid retrieval strategies for legal document retrieval.
4. Integrate lightweight open-source SLMs into a RAG framework.
5. Evaluate the effectiveness of the proposed framework in generating accurate and contextually grounded legal answers.
6. Investigate the trade-off between system performance and computational efficiency.

## 3. System Architecture

The proposed framework consists of several stages:

### 3.1 Legal Document Processing

Legal documents are processed and transformed into structured textual representations.

The preprocessing pipeline includes:

- Legal document extraction.
- Text normalization and cleaning.
- Structural preservation of legal provisions, including chapters, sections, articles, and paragraphs.
- Document segmentation and chunking.
- Metadata preparation for retrieval.

### 3.2 Embedding Generation

The processed legal documents are transformed into vector representations using embedding models.

The research investigates general-purpose and domain-specific embedding models, including:

| Model | Description |
|---|---|
| BGE-M3 | General-purpose multilingual embedding model |
| Multilingual E5 | Multilingual text embedding model |
| EmbeddingGemma | Lightweight embedding model |
| Fine-Tuned E5 | Domain-adapted embedding model |
| Fine-Tuned EmbeddingGemma | Domain-adapted embedding model |
| Embedding-crime-indo | Fine-tuned Indonesian criminal law embedding model |

**Proposed embedding model:**

[TextModel/Embedding-crime-indo](https://huggingface.co/TextModel/Embedding-crime-indo)

### 3.3 Document Retrieval

The retrieval component identifies relevant legal provisions based on the user's query.

The following retrieval strategies are investigated:

- **Dense Retrieval:** Semantic similarity search using vector embeddings.
- **Sparse Retrieval:** Keyword-based retrieval using BM25.
- **Hybrid Retrieval:** Combination of dense and sparse retrieval approaches.

FAISS is used as the vector similarity search engine.

### 3.4 Answer Generation

Retrieved legal documents are passed to an open-source Small Language Model (SLM) to generate answers.

The generation process follows a retrieval-grounded approach, where the language model is instructed to answer based on the retrieved legal provisions rather than relying solely on its parametric knowledge.

**Language Model Configuration:**

- Model: [Specify the selected open-source SLM]
- Inference Framework: Ollama / LangChain
- Prompting Strategy: Context-grounded legal question answering

### 3.5 RAG Evaluation

The system is evaluated across retrieval and generation dimensions.

**Retrieval Evaluation**

| Metric | Purpose |
|---|---|
| Recall@K | Measures the proportion of relevant documents retrieved |
| MRR@K | Measures the ranking position of the first relevant document |
| NDCG@K | Measures the quality of the ranked retrieval results |

**Generation Evaluation**

| Metric | Purpose |
|---|---|
| ROUGE-1 | Measures unigram overlap |
| ROUGE-2 | Measures bigram overlap |
| ROUGE-L | Measures longest common subsequence |
| BLEU | Measures n-gram precision |
| BERTScore | Measures semantic similarity between generated and reference answers |

**RAGAS Evaluation**

RAGAS is used to assess the quality of the RAG generation pipeline.

The evaluation may include:

- Faithfulness
- Answer Relevancy

The evaluation configuration and selected metrics should be reported alongside the experimental results.

## 4. Technology Stack

The project is implemented using Python and the LangChain ecosystem.

| Component | Technology | Version |
|---|---|---|
| Programming Language | Python | Specify version |
| LangChain | langchain | 0.3.27 |
| LangChain Core | langchain-core | 0.3.79 |
| LangChain Community | langchain-community | 0.3.27 |
| HuggingFace Integration | langchain-huggingface | 0.3.1 |
| Ollama Integration | langchain-ollama | 0.3.6 |
| Vector Database | faiss-cpu | 1.12.0 |
| Sparse Retrieval | rank-bm25 | 0.2.2 |
| Embedding Framework | sentence-transformers | 5.3.0 |
| Transformer Framework | transformers | 4.55.1 |
| Deep Learning Framework | torch | 2.6.0 |
| Web Framework | Flask | 2.3.2 |
| RAG Evaluation | ragas | 0.3.8 |

## 5. Installation

### 5.1 Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd <PROJECT_DIRECTORY>
```

### 5.2 Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 5.3 Install Dependencies

Install the dependencies using the following commands:

```bash
pip install langchain==0.3.27
pip install langchain-core==0.3.79
pip install langchain-community==0.3.27
pip install langchain-huggingface==0.3.1
pip install langchain-ollama==0.3.6
pip install faiss-cpu==1.12.0
pip install rank-bm25==0.2.2
pip install sentence-transformers==5.3.0
pip install flask==2.3.2
pip install transformers==4.55.1
pip install torch==2.6.0
pip install ragas==0.3.8
```

Alternatively, create a `requirements.txt` file containing the dependencies above and install them using:

```bash
pip install -r requirements.txt
```

### 5.4 Verify Installation

To verify the installed library versions:

```python
from importlib.metadata import version, PackageNotFoundError

packages = [
    "langchain",
    "langchain-core",
    "langchain-community",
    "langchain-huggingface",
    "langchain-ollama",
    "faiss-cpu",
    "rank-bm25",
    "sentence-transformers",
    "flask",
    "transformers",
    "torch",
    "ragas"
]

for package in packages:
    try:
        print(f"{package}: {version(package)}")
    except PackageNotFoundError:
        print(f"{package}: Not installed")
```

## 6. Fine-Tuned Embedding Model

The domain-specific embedding model developed in this research is available on Hugging Face:

**Model:** Embedding-crime-indo

**Model Repository:**

https://huggingface.co/TextModel/Embedding-crime-indo

The model is intended to improve semantic representations of Indonesian criminal law texts and support domain-specific legal information retrieval.

### Loading the Model

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="TextModel/Embedding-crime-indo",
    model_kwargs={
        "device": "cpu"
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)
```

Change the device configuration to `cuda` when a compatible GPU is available.

## 7. Experimental Setup

The experiments are designed to compare different embedding and retrieval configurations.

The experimental configurations include:

| Experiment | Retrieval Strategy | Embedding |
|---|---|---|
| Baseline | Sparse | BM25 |
| Experiment 1 | Dense | BGE-M3 |
| Experiment 2 | Hybrid | BGE-M3 |
| Experiment 3 | Dense | Multilingual E5 |
| Experiment 4 | Hybrid | Multilingual E5 |
| Experiment 5 | Dense | EmbeddingGemma |
| Experiment 6 | Hybrid | EmbeddingGemma |
| Experiment 7 | Dense | Fine-Tuned E5 |
| Experiment 8 | Hybrid | Fine-Tuned E5 |
| Experiment 9 | Dense | Fine-Tuned EmbeddingGemma |
| Experiment 10 | Hybrid | Fine-Tuned EmbeddingGemma |
| Proposed Model | Dense / Hybrid | Embedding-crime-indo |

*Note: The final experimental configurations should reflect the models and retrieval strategies actually evaluated in the paper.*

## 8. Evaluation Framework

The evaluation framework considers two primary dimensions:

1. **Retrieval Performance:** Evaluates whether the system retrieves the correct and relevant legal provisions.
2. **Answer Generation Performance:** Evaluates whether the generated answers are relevant, semantically accurate, and grounded in retrieved legal contexts.

RAGAS provides additional evaluation of the relationship between retrieved contexts, generated answers, and user queries.

The evaluation results are intended to identify the strengths and limitations of each retrieval and generation configuration.


*Note: This structure is a recommended organization and can be adjusted to match the actual repository.*

## 9. Reproducibility

To ensure experimental reproducibility, the following configurations should be documented:

- Python and library versions.
- Embedding model identifiers and versions.
- SLM model names and quantization configurations, if applicable.
- Dataset version and preprocessing procedures.
- Chunk size and chunk overlap.
- Retrieval parameters, including top-K.
- Dense and sparse retrieval weights.
- Generation parameters, including temperature and maximum tokens.
- Evaluation dataset and evaluation metrics.
- Hardware specifications and inference configuration.

## 11. Limitations

This research focuses on the retrieval and generation of answers from Indonesian criminal law documents.

The generated answers should be understood as research-oriented legal information rather than a substitute for professional legal advice.

The quality of the system depends on the completeness of the legal corpus, retrieval performance, embedding representations, and the ability of the selected SLM to interpret legal contexts correctly.

## 12. License and Citation

Please refer to the repository license and the respective licenses of the pretrained models and software dependencies.

If you use this work in academic research, please cite the corresponding paper:

```bibtex
@article{enhancing_lightweight_criminal_legal_qa,
  title={Enhancing Lightweight Criminal Legal QA: RAG with Fine-Tuned Embeddings and Open-Source SLM},
  author={<AUTHOR_NAMES>},
  year={<YEAR>},
  journal={<JOURNAL_OR_CONFERENCE>}
}
```

---

**Research Focus:** Lightweight Retrieval-Augmented Generation for Indonesian Criminal Legal Question Answering.

**Embedding Model:** [Embedding-crime-indo](https://huggingface.co/TextModel/Embedding-crime-indo)

**Evaluation Framework:** Retrieval Metrics, Text Similarity Metrics, and RAGAS.