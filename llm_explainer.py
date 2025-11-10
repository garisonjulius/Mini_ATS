"""
LLM Explanation Module
Generates natural language explanations for resume rankings using Google AI Studio.
"""

from typing import Tuple, List
from google import genai


class ResumeExplainer:
    def __init__(self, api_key: str = None, model: str = "gemini-2.5-flash"):
        """
        Initialize the LLM explainer.
        
        Args:
            api_key: Google AI Studio API key (if None, will use environment variable)
            model: Model to use for explanations
        """
        self.api_key = api_key
        self.model = model
        self.client = None
        
        if api_key:
            self.client = genai.Client(api_key=api_key)
        else:
            # Try to get from environment
            import os
            env_key = os.getenv("GEMINI_API_KEY")
            if env_key:
                self.client = genai.Client(api_key=env_key)
            else:
                print("Warning: No Google AI API key provided. Explanations will be disabled.")
    
    def is_available(self) -> bool:
        """Check if the explainer is available."""
        return self.client is not None
    
    def explain_ranking(self, job_description: str, resume_text: str, 
                       candidate_name: str, score: float) -> str:
        """
        Generate an explanation for why a resume scored a particular way.
        
        Args:
            job_description: The job description
            resume_text: The resume text
            candidate_name: Name of the candidate
            score: The similarity score
            
        Returns:
            Explanation text
        """
        if not self.is_available():
            return "Explanations unavailable (no API key provided)"
        
        prompt = f"""You are an expert at analyzing resumes and job matches.

Explain why this resume has a match score of {score:.2f} ({score*100:.1f}%) for the following job.

Job Description:
{job_description}

Resume ({candidate_name}):
{resume_text[:2000]}

Provide a brief 2-3 sentence explanation focusing on the key strengths and weaknesses."""
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )
            
            return response.text
        except Exception as e:
            return f"Error generating explanation: {e}"
    
    def explain_top_matches(self, ranked_results: List[Tuple[str, float, any]], 
                           job_description: str, resume_texts: List[str]) -> List[str]:
        """
        Generate explanations for the top N resumes.
        
        Args:
            ranked_results: List of (name, score, embedding) tuples
            job_description: The job description
            resume_texts: List of resume texts
            
        Returns:
            List of explanation strings
        """
        if not self.is_available():
            return []
        
        explanations = []
        
        # Create a mapping of names to resume texts
        name_to_index = {name: i for i, name in enumerate(ranked_results)}
        
        for name, score, _ in ranked_results[:3]:  # Top 3 only
            index = name_to_index.get(name, -1)
            if index >= 0 and index < len(resume_texts):
                resume_text = resume_texts[index]
                explanation = self.explain_ranking(job_description, resume_text, name, score)
                explanations.append(f"{name}: {explanation}")
        
        return explanations


def create_explainer(api_key: str = None) -> ResumeExplainer:
    """
    Helper function to create a resume explainer.
    
    Args:
        api_key: OpenAI API key (optional, can use environment variable)
        
    Returns:
        ResumeExplainer instance
    """
    return ResumeExplainer(api_key=api_key)

