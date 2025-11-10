# Project Architecture: How All Files Work Together

## 🏗️ System Architecture Overview

This project uses a **layered architecture** with three main components:

```
┌─────────────────────────────────────────────────────────────┐
│                    CLI (Command Line)                        │
│  resume_ranker.py  OR  enhanced_ranker.py                   │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ├─────────────────┐
                     │                 │
                     ▼                 ▼
         ┌───────────────────────┐  ┌───────────────────┐
         │  resume_ranker.py     │  │ llm_explainer.py │
         │  (Base Layer)         │  │ (Optional Layer) │
         └───────────────────────┘  └───────────────────┘
                     │                 │
                     └────────┬────────┘
                              ▼
                   ┌──────────────────────┐
                   │   enhanced_ranker.py │
                   │   (Combined Layer)   │
                   └──────────────────────┘
```

## 📁 File-by-File Breakdown

### 1. **resume_ranker.py** - The Foundation

**Purpose**: Core ranking engine without any LLM features

**Key Components**:

- **ResumeRanker Class**: The base class that handles everything
  - `extract_text_from_pdf()`: Uses PyPDF2 to extract text from PDFs
  - `load_resumes()`: Loads all PDFs from a folder, extracts text, keeps track of names
  - `rank_resumes()`: The magic happens here:
    1. Creates embeddings for job description and all resumes (using sentence-transformers)
    2. Calculates cosine similarity between job embedding and each resume embedding
    3. Sorts resumes by similarity score (highest = best match)
  - `display_results()`: Prints ranked results in a nice format

**Standalone Usage**: You can use this file alone for basic ranking without any LLM features.

**Data Flow**:

```
PDF Files → extract_text_from_pdf() → Text Strings
Job Description Text → encode() → Job Embedding
Resume Texts → encode() → Resume Embeddings → cosine_similarity() → Scores
Scores + Names → Sort → Ranked List → display_results()
```

---

### 2. **llm_explainer.py** - The Explanation Engine

**Purpose**: Adds AI-powered natural language explanations (optional feature)

**Key Components**:

- **ResumeExplainer Class**: Handles OpenAI API calls
  - `__init__()`: Sets up OpenAI client with API key (from parameter or environment)
  - `is_available()`: Checks if API key is available
  - `explain_ranking()`:
    - Takes job description, resume text, candidate name, and score
    - Builds a prompt asking GPT to explain the match
    - Calls OpenAI API and returns the explanation
  - `explain_top_matches()`: Bulk explanation for top 3 matches

**Dependencies**: Requires OpenAI API key to function

**When It Runs**: Only called if user enables explanations

---

### 3. **enhanced_ranker.py** - The Orchestrator

**Purpose**: Combines ranking + explanations into one powerful system

**Key Components**:

- **EnhancedResumeRanker Class**: Inherits from ResumeRanker (object-oriented inheritance!)
  - Inherits ALL functionality from ResumeRanker
  - Adds `rank_and_explain()` method:
    1. First calls parent's `rank_resumes()` to get scores
    2. Then calls LLM to generate explanations for top 3 matches
    3. Returns both ranked results AND explanations
  - `display_results_with_explanations()`: Shows both rankings and explanations

**How It Works**:

```python
class EnhancedResumeRanker(ResumeRanker):  # ← Inherits everything from ResumeRanker
    def __init__(self):
        super().__init__()  # ← Initializes parent class
        self.explainer = ResumeExplainer()  # ← Adds LLM capability
```

---

### 4. **requirements.txt** - The Dependencies

Lists all required Python packages:

- `sentence-transformers`: Creates the embeddings
- `PyPDF2`: Extracts text from PDFs
- `scikit-learn`: Calculates cosine similarity
- `numpy`: Numerical operations
- `openai`: For LLM explanations (optional)

---

### 5. **README.md** - User Documentation

Complete instructions for users on how to install, run, and use the system.

---

### 6. **example_job.txt** - Sample Data

Example job description showing the format users should provide.

---

### 7. **.gitignore** - Version Control

Prevents committing:

- PDF files (resumes)
- API keys
- Python cache files

## 🔄 Complete System Flow

### Option 1: Basic Ranking (resume_ranker.py)

```python
# User runs:
python resume_ranker.py --job job.txt --resumes folder/

# Internal flow:
1. Main reads job.txt → job_description string
2. ResumeRanker() initializes → loads embedding model
3. load_resumes() → extracts text from all PDFs
4. rank_resumes() → creates embeddings, calculates similarity
5. display_results() → prints ranked list
```

### Option 2: Enhanced Ranking with Explanations (enhanced_ranker.py)

```python
# User runs:
python enhanced_ranker.py --job job.txt --resumes folder/

# Internal flow:
1. Main reads job.txt → job_description string
2. EnhancedResumeRanker() initializes → loads embedding model + LLM explainer
3. load_resumes() → extracts text from all PDFs
4. rank_and_explain() →
   a. Calls parent's rank_resumes() to get scores
   b. Loops through top 3 results
   c. Calls explainer.explain_ranking() for each
   d. Combines scores + explanations
5. display_results_with_explanations() → prints both rankings AND explanations
```

## 🧩 Why This Architecture?

### 1. **Separation of Concerns**

- `resume_ranker.py`: Handles ranking logic only
- `llm_explainer.py`: Handles LLM interactions only
- `enhanced_ranker.py`: Combines them

### 2. **Flexibility**

- Users can run basic ranking without needing an OpenAI API key
- Users can choose to add explanations if they have an API key

### 3. **Inheritance Pattern**

```python
EnhancedResumeRanker(ResumeRanker)
```

This means:

- EnhancedResumeRanker gets ALL methods from ResumeRanker
- No code duplication
- Easy to maintain - fix bugs in one place
- Can add new features without breaking existing code

### 4. **Modularity**

Each file has a single, clear responsibility:

- One file = One purpose = Easy to understand

## 📊 Data Flow Example

**Input:**

- Job description: "Python Developer with 5 years experience"
- Resumes: `alice.pdf`, `bob.pdf`, `carol.pdf`

**Processing:**

```
1. extract_text_from_pdf("alice.pdf") → "Alice Johnson, Python expert..."
2. Extract all resume texts
3. model.encode(job_description) → [0.12, -0.45, 0.89, ...] (384 numbers)
4. model.encode(each resume) → Similar vectors
5. cosine_similarity(job_vector, resume_vectors) → [0.89, 0.75, 0.62]
6. Sort by scores → alice (0.89), bob (0.75), carol (0.62)
```

**Output:**

```
Ranking:
1. alice - 89.00%
2. bob - 75.00%
3. carol - 62.00%

Explanations (if enabled):
1. alice: "This resume scored 89% because Alice has strong Python experience..."
```

## 🎯 Key Relationships

1. **Inheritance**: `EnhancedResumeRanker` extends `ResumeRanker`
2. **Composition**: `EnhancedResumeRanker` contains a `ResumeExplainer`
3. **Dependency**: `enhanced_ranker.py` imports from both `resume_ranker.py` and `llm_explainer.py`
4. **Optional**: `llm_explainer.py` is only used when OpenAI API key is available

This architecture makes the system:

- ✅ Easy to understand
- ✅ Easy to test (each component independently)
- ✅ Easy to extend (add new features without breaking old ones)
- ✅ Flexible (users choose features they want)
