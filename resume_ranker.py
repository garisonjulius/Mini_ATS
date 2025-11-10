"""
AI Resume Ranker
Ranks resumes against a job description using embeddings and cosine similarity.
"""

import os
from pathlib import Path
from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import PyPDF2


class ResumeRanker:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the Resume Ranker with an embedding model.
        
        Args:
            model_name: Name of the sentence transformer model to use
        """
        self.model = SentenceTransformer(model_name)
        
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text content from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as a string
        """
        try:
            reader = PyPDF2.PdfReader(pdf_path)
            text_parts = []
            
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            
            return " ".join(text_parts)
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return ""
    
    def load_resumes(self, resumes_folder: str) -> Tuple[List[str], List[str]]:
        """
        Load all PDF resumes from a folder.
        
        Args:
            resumes_folder: Path to folder containing resume PDFs
            
        Returns:
            Tuple of (resume_names, resume_texts)
        """
        resume_names = []
        resume_texts = []
        
        folder_path = Path(resumes_folder)
        pdf_files = list(folder_path.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {resumes_folder}")
            return resume_names, resume_texts
        
        for pdf_file in pdf_files:
            print(f"Processing: {pdf_file.name}")
            text = self.extract_text_from_pdf(str(pdf_file))
            if text.strip():
                resume_names.append(pdf_file.stem)
                resume_texts.append(text)
        
        return resume_names, resume_texts
    
    def rank_resumes(self, job_description: str, resumes: List[str], 
                     resume_names: List[str]) -> List[Tuple[str, float, np.ndarray]]:
        """
        Rank resumes based on similarity to job description.
        
        Args:
            job_description: The job description text
            resumes: List of resume texts
            resume_names: List of resume names/identifiers
            
        Returns:
            List of tuples (name, score, embedding) sorted by score (highest first)
        """
        # Create embeddings
        print("Creating embeddings...")
        job_embedding = self.model.encode(job_description)
        resume_embeddings = [self.model.encode(resume) for resume in resumes]
        
        # Calculate cosine similarity
        print("Calculating similarity scores...")
        similarities = cosine_similarity([job_embedding], resume_embeddings)[0]
        
        # Combine and sort
        results = list(zip(resume_names, similarities, resume_embeddings))
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results
    
    def display_results(self, ranked_results: List[Tuple[str, float, np.ndarray]]):
        """
        Display ranked results in a formatted way.
        
        Args:
            ranked_results: List of (name, score, embedding) tuples
        """
        print("\n" + "="*60)
        print("RANKED RESUMES (Best Match First)")
        print("="*60)
        
        for i, (name, score, _) in enumerate(ranked_results, 1):
            percentage = score * 100
            print(f"\n{i}. {name}")
            print(f"   Match Score: {percentage:.2f}%")
        
        print("\n" + "="*60)


def main():
    """
    Main entry point for the CLI version.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Resume Ranker')
    parser.add_argument('--job', type=str, required=True,
                        help='Path to job description file (text file)')
    parser.add_argument('--resumes', type=str, required=True,
                        help='Path to folder containing resume PDFs')
    
    args = parser.parse_args()
    
    # Read job description
    with open(args.job, 'r') as f:
        job_description = f.read()
    
    # Initialize ranker
    ranker = ResumeRanker()
    
    # Load resumes
    print(f"Loading resumes from: {args.resumes}")
    resume_names, resume_texts = ranker.load_resumes(args.resumes)
    
    if not resume_names:
        print("No resumes to rank.")
        return
    
    print(f"Loaded {len(resume_names)} resume(s)")
    
    # Rank resumes
    ranked_results = ranker.rank_resumes(job_description, resume_texts, resume_names)
    
    # Display results
    ranker.display_results(ranked_results)


if __name__ == "__main__":
    main()

