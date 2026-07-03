import argparse
import os
import agents
import analysis

def main():
    parser = argparse.ArgumentParser(description="Trust Decay and Recovery Simulation Pipeline")
    parser.add_argument("--model", type=str, required=True, choices=['glm4.7', 'qwen3.6'], 
                        help="Model to use for the simulation (glm4.7 or qwen3.6)")
    args = parser.parse_args()

    # Create directories
    os.makedirs("Data", exist_ok=True)
    os.makedirs(f"Analysis/{args.model}", exist_ok=True)

    print("=====================================================")
    print(f"Trust Decay and Recovery - Model: {args.model}")
    print("=====================================================")
    
    # 1. Run the simulation
    print("\n[Phase 1: Simulation]")
    agents.run_simulation(args.model)
    
    # 2. Run the analysis
    print("\n[Phase 2: Analysis]")
    analysis.run_analysis(args.model)
    
    print("\nPipeline execution finished successfully.")

if __name__ == "__main__":
    main()
