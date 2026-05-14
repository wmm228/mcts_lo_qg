import argparse
import yaml
import os
from learning_path_agent.agent import LearningPathAgent

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description='Run Learning Path Agent')
    # Default to the config file inside learning_path_agent directory
    parser.add_argument('--config_dir', type=str, default='./learning_path_agent/config.yaml')
    parser.add_argument('--need_id', type=int, default=0)
    
    args = parser.parse_args()
    config_dict = load_config(args.config_dir)
    
    # Override need_id
    config_dict['need_id'] = args.need_id
    
    # Ensure data_dir is set (if empty in config, set a default for testing)
    if not config_dict.get('data_dir'):
        config_dict['data_dir'] = 'data/train_questions_q2_new.json'
        
    agent = LearningPathAgent(**config_dict)
    result = agent.run()
    
    print("\nGenerated Learning Path:")
    for step in result['path']:
        print(f"\n[{step['bloom_level']}]")
        print(f"Question: {step['question']}")

if __name__ == "__main__":
    main()
