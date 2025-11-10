"""
Enhanced Resume Ranker with LLM Explanations
Combines the ranking system with natural language explanations.
"""

import os
from typing import List
from resume_ranker import ResumeRanker
from llm_explainer import ResumeExplainer


class EnhancedResumeRanker(ResumeRanker):
    """
    Enhanced version of ResumeRanker with LLM explanations.
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', 
                 google_api_key: str = None, use_explanations: bool = True):
        """
        Initialize the Enhanced Resume Ranker.
        
        Args:
            model_name: Name of the sentence transformer model
            google_api_key: Google AI Studio API key for explanations
            use_explanations: Whether to enable LLM explanations
        """
        super().__init__(model_name)
        self.use_explanations = use_explanations
        
        if use_explanations:
            self.explainer = ResumeExplainer(api_key=google_api_key)
        else:
            self.explainer = None
    
    def rank_and_explain(self, job_description: str, resumes: List[str], 
                         resume_names: List[str]) -> tuple:
        """
        Rank resumes and generate explanations for top matches.
        
        Args:
            job_description: The job description
            resumes: List of resume texts
            resume_names: List of resume names
            
        Returns:
            Tuple of (ranked_results, explanations)
        """
        # Rank resumes
        ranked_results = self.rank_resumes(job_description, resumes, resume_names)
        
        # Generate explanations if enabled
        explanations = []
        if self.use_explanations and self.explainer and self.explainer.is_available():
            print("\nGenerating explanations for top matches...")
            
            # Get resume texts in the same order as ranked_results
            name_to_text = {name: text for name, text in zip(resume_names, resumes)}
            
            for i, (name, score, _) in enumerate(ranked_results[:3]):  # Top 3 only
                resume_text = name_to_text.get(name, "")
                if resume_text:
                    print(f"  Analyzing {name}...")
                    explanation = self.explainer.explain_ranking(
                        job_description, resume_text, name, score
                    )
                    explanations.append({
                        'rank': i + 1,
                        'name': name,
                        'score': score,
                        'explanation': explanation
                    })
        
        return ranked_results, explanations
    
    def display_results_with_explanations(self, ranked_results, explanations):
        """
        Display ranked results with LLM explanations.
        
        Args:
            ranked_results: List of (name, score, embedding) tuples
            explanations: List of explanation dictionaries
        """
        # Display basic rankings
        self.display_results(ranked_results)
        
        # Display explanations if available
        if explanations:
            print("\n" + "="*60)
            print("AI EXPLANATIONS (Top Matches)")
            print("="*60)
            
            for exp in explanations:
                print(f"\n{exp['rank']}. {exp['name']} (Score: {exp['score']*100:.2f}%)")
                print(f"   {exp['explanation']}")


def main():
    """
    Main entry point with explanations support.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced AI Resume Ranker with Explanations')
    parser.add_argument('--job', type=str, required=True,
                        help='Path to job description file (text file)')
    parser.add_argument('--resumes', type=str, required=True,
                        help='Path to folder containing resume PDFs')
    parser.add_argument('--google-key', type=str, default=None,
                        help='Google AI Studio API key for explanations (or set GOOGLE_AI_API_KEY env var)')
    parser.add_argument('--no-explanations', action='store_true',
                        help='Disable LLM explanations')
    
    args = parser.parse_args()
    
    # Read job description
    with open(args.job, 'r') as f:
        job_description = f.read()
    
    # Initialize ranker
    use_explanations = not args.no_explanations
    ranker = EnhancedResumeRanker(
        google_api_key=args.google_key,
        use_explanations=use_explanations
    )
    
    # Load resumes
    print(f"Loading resumes from: {args.resumes}")
    resume_names, resume_texts = ranker.load_resumes(args.resumes)
    
    if not resume_names:
        print("No resumes to rank.")
        return
    
    print(f"Loaded {len(resume_names)} resume(s)")
    
    # Rank and explain
    ranked_results, explanations = ranker.rank_and_explain(
        job_description, resume_texts, resume_names
    )
    
    # Display results with explanations
    ranker.display_results_with_explanations(ranked_results, explanations)


if __name__ == "__main__":
    main()


