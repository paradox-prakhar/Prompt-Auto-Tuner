import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import json
import re

class LLMJudge:
    def __init__(self, model_id="Qwen/Qwen1.5-0.5B-Chat"): # Using a chat-tuned model for reasoning
        print(f"--- Initializing LLM Judge: {model_id} ---")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.pipe = pipeline(
            "text-generation",
            model=model_id,
            tokenizer=self.tokenizer,
            device_map="auto",
            model_kwargs={"load_in_4bit": True}
        )
        
    def evaluate_response(self, system_prompt, input_text, model_output):
        """
        Expert Evaluation Rubric.
        Returns a score from 0.0 to 1.0.
        """
        judging_prompt = f"""
        [SYSTEM]
        You are an Expert Prompt Evaluator. Your goal is to grade an AI's response based on a specific System Prompt.
        
        [CRITERIA]
        1. Structural Integrity: Is the JSON/Data perfectly formatted?
        2. Instruction Following: Did the AI follow the specific nuance of the prompt?
        3. Hallucination: Did the AI add any information not present in the input?
        
        [TASK]
        SYSTEM PROMPT: {system_prompt}
        USER INPUT: {input_text}
        AI RESPONSE: {model_output}
        
        [OUTPUT]
        Rate the response quality from 1 to 10. 
        Only return the number followed by a one-sentence justification.
        Format: SCORE: [N] | REASON: [TEXT]
        """
        
        try:
            result = self.pipe(judging_prompt, max_new_tokens=50, do_sample=False)
            response_text = result[0]['generated_text']
            
            # Extract score
            match = re.search(r"SCORE:\s*(\d+)", response_text)
            if match:
                score_raw = int(match.group(1))
                # Normalize to 0-1.0 and ensure it is strictly between 0 and 1
                normalized_score = max(0.001, min(0.999, score_raw / 10.0))
                return normalized_score, response_text.split("|")[-1].strip()
            
            return 0.5, "Could not find numeric score in judge response."
        except Exception as e:
            print(f"Judge Error: {e}")
            return 0.001, str(e) # Clamped error score

# Example Usage
if __name__ == "__main__":
    judge = LLMJudge()
    s, r = judge.evaluate_response("Be concise.", "Hello", "{'greeting': 'hi'}")
    print(f"Final Judge Verdict: {s} ({r})")
