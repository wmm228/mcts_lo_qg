import json
import os
import time
import logging
from datetime import timedelta
from learning_path_agent.utils import LLMModel
from learning_path_agent.mcts import PathMCTS

class LearningPathAgent:
    def __init__(self, **kwargs):
        self.config = kwargs
        self.need_id = kwargs.get('need_id', 0)
        self.data_dir = kwargs.get('data_dir')
        self.log_dir = kwargs.get('log_dir', './logs/path_agent')
        
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
            
        self.logger = self._setup_logger()
        
        # Initialize LLM
        base_model_setting = kwargs.get('base_model_setting', {})
        self.llm = LLMModel(
            model_name=base_model_setting.get("model_name", "gpt-4o"),
            api_key=base_model_setting.get("api_key", ""),
            base_url=base_model_setting.get("base_url", "")
        )
        
        # Initialize Evaluation LLM (use base settings if eval settings not provided)
        eval_model_setting = kwargs.get('eval_model_setting')
        if eval_model_setting:
            self.eval_llm = LLMModel(
                model_name=eval_model_setting.get("model_name", "gpt-4o"),
                api_key=eval_model_setting.get("api_key", ""),
                base_url=eval_model_setting.get("base_url", "")
            )
        else:
            self.eval_llm = self.llm
        
        self.needs = self._load_needs()
        
        # MCTS Config
        self.search_setting = kwargs.get('search_setting', {})
        

    def _setup_logger(self):
        logger = logging.getLogger(f'PathAgent_{self.need_id}')
        logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        if logger.handlers:
            logger.handlers.clear()
            
        log_file = os.path.join(self.log_dir, f'process_{self.need_id}.log')
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        fh.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        fh.setFormatter(formatter)
        
        logger.addHandler(fh)
        return logger

    def _load_needs(self):
        with open(self.data_dir, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data[self.need_id]['needs']

    def run(self):
        print(f"Starting Learning Path Generation for Need ID: {self.need_id}")
        self.logger.info(f"=== Starting Session for Need ID: {self.need_id} ===")
        start_time = time.time()
        
        mcts = PathMCTS(
            llm=self.llm,
            eval_llm=self.eval_llm,
            needs=self.needs,
            config=self.search_setting,
            logger=self.logger
        )
        
        best_path_nodes = mcts.run()
        
        end_time = time.time()
        exe_time = str(timedelta(seconds=end_time-start_time)).split('.')[0]
        
        result = self._format_result(best_path_nodes)
        self._save_result(result)
        self.visualize_tree(mcts.root)
        
        self.logger.info(f"=== Session Finished in {exe_time} ===")
        return result

    def _format_result(self, nodes):
        path_data = []
        total_score = 0
        if nodes:
            # Last node contains the accumulated value from simulations
            # We can use the leaf node's average value as a proxy for path score
            leaf_node = nodes[-1]
            if leaf_node.visits > 0:
                total_score = leaf_node.value / leaf_node.visits
            else:
                total_score = leaf_node.value

        # Filter out virtual root (first node if it's virtual)
        start_index = 0
        if nodes and nodes[0].is_virtual_root():
            start_index = 1

        for i, node in enumerate(nodes[start_index:]):
            path_data.append({
                "step": i + 1,
                "bloom_level": node.bloom_level,
                "thought": node.thought,
                "question": node.question,
                "mcts_visits": node.visits,
                "mcts_value": node.value
            })
        
        return {
            "need_id": self.need_id,
            "total_path_score": total_score,
            "path": path_data
        }

    def _save_result(self, result):
        filename = os.path.join(self.log_dir, f"path_result_{self.need_id}.json")
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=4)
        print(f"Result saved to {filename}")

    def visualize_tree(self, root_node, filename=None):
        if not filename:
            filename = os.path.join(self.log_dir, f"tree_viz_{self.need_id}.txt")
            
        def _build_tree_str(node, prefix="", is_last=True):
            connector = "└── " if is_last else "├── "
            
            # Display logic for Virtual Root vs Normal Node
            if node.is_virtual_root():
                node_desc = "[Virtual Root] (Target: {})".format(self.needs.get("bloom_level", "Unknown"))
            else:
                # 截断问题文本以便显示
                q_text = node.question.split('\n')[0][:30].replace('\n', ' ') + "..."
                node_desc = f"[{node.bloom_level}] (Visits: {node.visits}, Value: {node.value:.2f}) - {q_text}"
            
            node_str = f"{prefix}{connector}{node_desc}\n"
            
            prefix += "    " if is_last else "│   "
            
            child_count = len(node.children)
            for i, child in enumerate(node.children):
                is_last_child = (i == child_count - 1)
                node_str += _build_tree_str(child, prefix, is_last_child)
                
            return node_str

        tree_str = _build_tree_str(root_node)
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(tree_str)
            
        print(f"Tree visualization saved to {filename}")
        return tree_str
