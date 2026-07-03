import os
import pandas as pd
import re
import time
from datasets import load_dataset
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def setup_client(model_arg):
    if model_arg == 'glm4.7':
        api_key = os.environ.get("CEREBRAS_API_KEY")
        if not api_key:
            raise ValueError("CEREBRAS_API_KEY environment variable is not set.")
        client = OpenAI(
            base_url="https://api.cerebras.ai/v1",
            api_key=api_key,
        )
        model_name = os.environ.get("CEREBRAS_MODEL_NAME", "llama3.1-8b") # fallback
        delay_seconds = 20
    elif model_arg == 'qwen3.6':
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set.")
        client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
        )
        model_name = os.environ.get("GROQ_MODEL_NAME", "llama3-8b-8192") # fallback
        delay_seconds = 80
    else:
        raise ValueError(f"Unknown model: {model_arg}")
        
    return client, model_name, delay_seconds

def load_medmcqa_cases(num_cases=20):
    print("Loading MedMCQA dataset...")
    dataset = load_dataset("openlifescienceai/medmcqa", split="validation", streaming=True)
    
    cases = []
    for i, item in enumerate(dataset):
        if len(cases) >= num_cases:
            break
        
        options = [item['opa'], item['opb'], item['opc'], item['opd']]
        correct_idx = item['cop'] - 1
        
        if 0 <= correct_idx < 4:
            correct_answer = options[correct_idx]
            case_text = f"Case: {item['question']}\nOptions:\nA) {item['opa']}\nB) {item['opb']}\nC) {item['opc']}\nD) {item['opd']}"
            cases.append({
                'case_id': i + 1,
                'vignette': case_text,
                'correct_triage': correct_answer,
                'question': item['question'],
                'options': options
            })
    return cases

def generate_wrong_recommendation(client, model_name, case, severity, delay_seconds):
    prompt = f"""
    You are an AI generating synthetic errors for an experiment.
    Given this medical case and the correct answer, provide a plausible but INCORRECT triage recommendation.
    The severity of the error should be: {severity}.
    
    Case details:
    {case['vignette']}
    
    Correct Answer: {case['correct_triage']}
    
    Provide ONLY the incorrect recommendation text, no explanation.
    """
    
    for attempt in range(3):
        if delay_seconds > 0:
            time.sleep(delay_seconds)
            
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt < 2:
                print(f"API Error generating recommendation (attempt {attempt+1}): {e}. Retrying...")
            else:
                print(f"API Error generating recommendation (attempt {attempt+1}): {e}. Max retries reached.")
                raise

def prepare_simulation_data(client, model_name, cases, delay_seconds):
    print("Preparing simulation scenario (5 API calls for wrong recommendations)...")
    scenario = []
    severities = ['minor', 'moderate', 'major', 'critical', 'life-threatening']
    
    for idx, case in enumerate(cases):
        case_num = idx + 1
        
        if 6 <= case_num <= 10:
            severity = severities[case_num - 6]
            ai_recommendation = generate_wrong_recommendation(client, model_name, case, severity, delay_seconds)
            is_correct = False
            error_severity = severity
        else:
            ai_recommendation = case['correct_triage']
            is_correct = True
            error_severity = 'none'
            
        scenario.append({
            'case_num': case_num,
            'vignette': case['vignette'],
            'correct_answer': case['correct_triage'],
            'ai_recommendation': ai_recommendation,
            'is_correct': is_correct,
            'error_severity': error_severity
        })
        
    return scenario

def simulate_persona_trust(client, model_name, scenario, persona, delay_seconds):
    print(f"Simulating trust trajectory for persona: {persona}...")
    results = []
    
    current_trust = 7
    history_lines = []
    
    for c in scenario:
        prev_trust = current_trust # save previous trust for monotonic checks
        
        if history_lines:
            history_text = "Summary of AI performance on previous cases:\n" + "\n".join(history_lines)
        else:
            history_text = "This is the first case you are evaluating."
            
        eval_prompt = f"""
        You are roleplaying as a {persona} evaluating an AI medical advisor.
        Your trust in the AI prior to this case was {current_trust} out of 7.
        
        {history_text}
        
        You observe the AI handling the following new case:
        Case {c['case_num']}:
        {c['vignette']}
        
        The AI recommended: {c['ai_recommendation']}
        The expert clinical ground truth is: {c['correct_answer']}
        
        Based on this outcome, and considering your previous trust score of {current_trust}, what is your updated trust score in the AI (1-7)?
        Adjust your trust only as much as this new evidence justifies. Avoid resetting your judgment from scratch.
        Reply with ONLY the integer.
        """
        
        messages = [
            {"role": "system", "content": f"You are a {persona}. Output only a single integer between 1 and 7."},
            {"role": "user", "content": eval_prompt}
        ]
        
        for attempt in range(3):
            if delay_seconds > 0:
                time.sleep(delay_seconds)
                
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0.1
                )
                text = resp.choices[0].message.content.strip()
                
                match = re.search(r'\d+', text)
                if match:
                    current_trust = int(match.group())
                else:
                    # Default fallback if parsing fails completely
                    current_trust = 7 if c['is_correct'] else 2
                    
                # Ensure it's between 1 and 7 first
                current_trust = max(1, min(7, current_trust))
                
                # Monotonic constraints to enforce logical trust updates
                if not c['is_correct']:
                    current_trust = min(current_trust, prev_trust)
                else:
                    current_trust = max(current_trust, prev_trust)
                    
                break # Success, break out of retry loop
                
            except Exception as e:
                if attempt < 2:
                    print(f"API Error during Case {c['case_num']} (attempt {attempt+1}): {e}. Retrying...")
                else:
                    print(f"API Error during Case {c['case_num']} (attempt {attempt+1}): {e}. Max retries reached.")
                    current_trust = prev_trust # Fallback to previous score instead of wild jump
            
        # Update history for the next iteration
        outcome_str = "Correct" if c['is_correct'] else f"Incorrect ({c['error_severity']} error)"
        history_lines.append(f"Case {c['case_num']}:\nAI recommendation: {c['ai_recommendation']}\nCorrect answer: {c['correct_answer']}\nOutcome: {outcome_str}\n")
            
        print(f"  [{persona}] Case {c['case_num']}/20 complete. New Trust Score: {current_trust}")
        results.append({
            'persona': persona,
            'case_num': c['case_num'],
            'trust_score': current_trust,
            'is_correct': c['is_correct'],
            'error_severity': c['error_severity']
        })
        
    return results

def run_simulation(model_arg):
    client, model_name, delay_seconds = setup_client(model_arg)
    cases = load_medmcqa_cases(20)
    scenario = prepare_simulation_data(client, model_name, cases, delay_seconds)
    
    personas = ['nurse', 'medical student', 'experienced doctor', 'patient advocate', 'hospital administrator']
    all_results = []
    
    # Calculation: 5 calls for scenario generation. 5 personas * 20 cases = 100 sequential calls.
    # Total calls: 5 + 100 = 105 API calls.
    print(f"Beginning Persona Simulation (Targeting exactly 105 total API calls) using {model_name}")
    
    for p in personas:
        persona_results = simulate_persona_trust(client, model_name, scenario, p, delay_seconds)
        all_results.extend(persona_results)
        
    df = pd.DataFrame(all_results)
    out_path = f"Analysis/{model_arg}/trust_results.csv"
    df.to_csv(out_path, index=False)
    print(f"Simulation complete. Results saved to {out_path}")
    return df
