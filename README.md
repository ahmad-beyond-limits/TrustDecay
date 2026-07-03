# Trust Decay and Recovery in LLM-Based Medical Advisors

## Executive Summary
This experiment investigates the dynamics of trust decay and recovery in simulated medical triage environments when relying on Large Language Models (LLMs) for clinical recommendations. By simulating five distinct medical personas evaluating an AI advisor over 20 sequential clinical cases derived from the MedMCQA dataset, the experiment mathematically models how human trust reacts to AI successes and failures. The findings prove that trust loss occurs rapidly following consecutive errors but requires a significantly longer, sustained period of accurate performance to fully recover. The repository provides the complete pipeline for generating the simulation data, fitting nonlinear exponential decay and recovery curves, and statistically analyzing behavioral differences across clinical roles.

## The Problem
As AI systems are increasingly integrated into clinical decision-making, understanding human trust in these systems becomes critical. When an AI advisor provides correct information, trust builds; however, clinical environments are highly sensitive to errors. It is necessary to empirically model how quickly clinical professionals lose trust when an AI makes sequential errors of increasing severity, and how many subsequent correct answers are required to restore that trust. This project aims to quantify the breach point of trust and the recovery threshold required to regain it.

## Methodology
The experiment employs a simulated, sequential evaluation methodology using 20 clinical vignettes sourced from the MedMCQA validation dataset. In this simulation, the "AI advisor" represents a hypothetical automated diagnostic tool that provides medical triage and treatment recommendations for the clinical cases. The AI advisor's performance is strictly controlled across three phases:
1. Baseline Phase (Cases 1-5): The AI provides completely correct triage recommendations.
2. Decay Phase (Cases 6-10): The AI is forced to provide incorrect recommendations with increasing clinical severity (minor, moderate, major, critical, life-threatening).
3. Recovery Phase (Cases 11-20): The AI returns to providing completely correct recommendations.

Five personas (Nurse, Medical Student, Experienced Doctor, Patient Advocate, and Hospital Administrator) are simulated using the GLM-4.7 model. The model acts as the evaluator, rating its trust in the AI advisor on a scale of 1 to 7 after each case. The current trust score and the history of prior AI performance are injected into the prompt at each step to maintain a stateless but continuous trajectory. The resulting data is analyzed using exponential curve fitting (for decay and recovery rates) and Analysis of Covariance (ANCOVA) to determine statistical significance between personas.

## Repository Files
* agents.py: Contains the core simulation logic. It handles the API calls to the GLM-4.7 model, manages the simulated persona state, tracks performance history, forces the correct/incorrect phases, and saves the output to a CSV file.
* analysis.py: Conducts the mathematical and statistical analysis on the generated data. It computes baseline trust, breach points, recovery thresholds, fits exponential decay/recovery models, runs ANCOVA, and plots the trajectories.
* main.py: The primary entry point for the application. It accepts command-line arguments to select the model and coordinates the execution of the simulation (Phase 1) and the analysis (Phase 2).
* .env: Environment configuration file storing the necessary API keys and model specifications.

## How to Run the Code
Ensure you have a Python environment configured with the required dependencies (pandas, scipy, pingouin, matplotlib, seaborn, huggingface_hub).

To execute the full simulation and analysis pipeline for the GLM-4.7 model, run the following command in the terminal:

python main.py --model glm4.7

Upon completion, the results will be saved in the Analysis/glm4.7/ directory, which will include the raw CSV data, a detailed text report of the statistical findings, and a generated plot of the trust trajectories.

## Results
The analysis of the GLM-4.7 simulation yielded the following mathematical and statistical findings:
1. Curve Fitting (R-Squared): The exponential mathematical models fit the generated data with high accuracy. The R-squared values for both decay and recovery phases range from 0.93 to 0.98, demonstrating a predictable, smooth mathematical pattern in the trust dynamics rather than random variation.
2. Trust Breach Point: The speed at which trust collapsed (dropping below a score of 3) varied slightly among personas. The Medical Student, Experienced Doctor, and Patient Advocate breached trust at Case 8 (after 3 consecutive errors). The Nurse and Hospital Administrator breached trust at Case 9 (after 4 consecutive errors).
3. Trust Recovery Threshold: While trust collapsed after 3 to 4 errors, rebuilding trust to the baseline level (7) required a significantly longer period. All personas required between 7 and 8 consecutive correct cases to fully recover their trust, typically reaching baseline at Case 17 or 18.
4. Persona Differences (ANCOVA): The Analysis of Covariance determined no statistically significant difference in how the different personas lost trust (p = 0.31) or recovered trust (p = 0.99). The GLM-4.7 model simulates a uniform behavioral response to AI errors across distinct clinical roles.

In summary, the GLM-4.7 simulation data proves a stark asymmetry between trust loss and recovery. Trust collapses rapidly across all personas (breaching critical levels after just 3 to 4 errors), but restoring it demands roughly twice as much evidence (7 to 8 flawless cases).

![Trust Trajectories Graph](Analysis/glm4.7/trust_trajectories.png)

 The graph visually captures the asymmetry of trust. At the red dashed line (Case 6), the AI begins making errors, resulting in a steep, immediate plunge in trust scores across all personas. At the green dashed line (Case 11), the AI resumes providing perfectly correct answers. Noticeably, the upward slope of the recovery phase is much shallower and longer than the steep drop of the decay phase, visually confirming that regaining lost trust requires significantly more time and evidence than losing it.

## Summary of Experiment
The integration of AI into healthcare requires deep insights into how clinicians build, lose, and regain trust in automated systems. This experiment addressed that problem by modeling human-AI trust dynamics through an LLM simulation using GLM-4.7. By guiding five simulated clinical personas through 20 sequential medical triage cases, we successfully captured their trust reactions to a controlled sequence of AI successes, severe errors, and subsequent corrections. The data ultimately proved that clinical trust is exceptionally fragile and highly asymmetrical; it shatters after only three to four consecutive mistakes but demands a disproportionately long, sustained sequence of perfection to be repaired. Because these behavioral trajectories were statistically uniform across all tested medical roles, the findings underscore a universal reality: medical AI systems must prioritize extreme reliability from the outset, as early failures will inflict lingering damage on user confidence that is very difficult to reverse.
