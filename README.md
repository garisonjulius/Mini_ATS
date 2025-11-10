# AI Resume Ranker

An intelligent system that ranks resumes against job descriptions using embeddings and cosine similarity, with optional AI-powered explanations.

## Features

- 🚀 Automatic PDF text extraction from resumes
- 🧠 AI-powered semantic matching using sentence transformers
- 📊 Cosine similarity scoring
- 💡 Optional LLM explanations for top matches
- 🖥️ Simple CLI interface

## Installation

1. Clone or download this repository

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Set up Google AI Studio API for explanations:

```bash
export GEMINI_API_KEY="your-api-key-here"
```

Or get your API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

## Quick Start

### Basic Usage (Without Explanations)

1. Create a folder with your resume PDFs (e.g., `resumes/`)
2. Create a job description text file (e.g., `job.txt`)
3. Run the ranker:

```bash
python resume_ranker.py --job job.txt --resumes resumes/
```

### With AI Explanations

You have two options to provide your Google AI Studio API key:

**Option 1: Using environment variable (recommended)**

If you set the environment variable (as shown in Installation step 3), just run:

```bash
python enhanced_ranker.py --job job.txt --resumes resumes/
```

**Option 2: Pass API key via command line**

```bash
python enhanced_ranker.py --job job.txt --resumes resumes/ --google-key "your-actual-api-key-here"
```

**Note:** If no API key is provided (neither via environment variable nor command line), the system will rank resumes but skip explanations.

## Example

### Job Description (`job.txt`)

```
We are looking for a Senior Software Engineer with:
- 5+ years of experience in Python and JavaScript
- Strong background in web development
- Experience with cloud platforms (AWS/GCP)
- Excellent communication skills
```

### Command

```bash
python resume_ranker.py --job job.txt --resumes ./resumes/
```

### Output

```
Loading resumes from: ./resumes/
Processing: alice_johnson.pdf
Processing: bob_smith.pdf
Processing: carol_williams.pdf
Loaded 3 resume(s)
Creating embeddings...
Calculating similarity scores...

============================================================
RANKED RESUMES (Best Match First)
============================================================

1. alice_johnson
   Match Score: 89.23%

2. bob_smith
   Match Score: 75.18%

3. carol_williams
   Match Score: 62.45%

============================================================
```

## Project Structure

```
Mini_ATS/
├── resume_ranker.py      # Core ranking system
├── enhanced_ranker.py     # Version with LLM explanations
├── llm_explainer.py      # LLM explanation module
├── requirements.txt       # Dependencies
├── README.md             # This file
└── Overview.txt          # Project overview
```

## How It Works

1. **Text Extraction**: Uses PyPDF2 to extract text from PDF resumes
2. **Embeddings**: Converts job description and resumes into vector embeddings using sentence-transformers
3. **Similarity**: Calculates cosine similarity between job description and each resume
4. **Ranking**: Sorts resumes by similarity score
5. **Explanations** (optional): Uses Google Gemini to explain why top resumes scored well

## Dependencies

- `sentence-transformers`: For creating embeddings
- `PyPDF2`: For PDF text extraction
- `scikit-learn`: For cosine similarity calculation
- `google-genai`: For LLM explanations (optional)
- `numpy`: For numerical operations

## Customization

### Changing the Embedding Model

Edit the model name in the code:

```python
ranker = ResumeRanker(model_name='all-mpnet-base-v2')  # Larger, more accurate model
```

### Disabling Explanations

Use the basic ranker or pass `--no-explanations`:

```bash
python enhanced_ranker.py --job job.txt --resumes resumes/ --no-explanations
```

## License

This project is provided as-is for educational and professional use.
