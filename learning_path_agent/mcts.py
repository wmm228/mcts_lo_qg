import copy
import re
import json
import numpy as np
from typing import List, Optional
from learning_path_agent.node import PathNode
from learning_path_agent.prompts import (
    path_generation_prompt,
    path_evaluation_prompt,
    path_completion_prompt,
    initial_node_prompt
)
from learning_path_agent.utils import LLMModel

BLOOM_LEVELS = ["记忆", "理解", "应用", "分析", "评价", "创造"]
# Mapping for comparison
BLOOM_MAP = {k: v for v, k in enumerate(BLOOM_LEVELS)}

def get_next_bloom(current: str) -> Optional[str]:
    idx = BLOOM_MAP.get(current)
    if idx is None or idx >= len(BLOOM_LEVELS) - 1:
        return None
    return BLOOM_LEVELS[idx + 1]

def is_bloom_reached(current: str, target: str) -> bool:
    return BLOOM_MAP.get(current, 0) >= BLOOM_MAP.get(target, 0)

def extract_xml_tag(text: str, tag: str) -> str:
    pattern = f"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

class PathMCTS:
    def __init__(self, llm: LLMModel, needs: dict, config: dict, logger=None, eval_llm: LLMModel = None):
        self.llm = llm
        self.eval_llm = eval_llm if eval_llm else llm
        self.needs = needs
        self.config = config
        self.logger = logger
        self.target_bloom = needs.get("bloom_level", "应用")
        
        # Determine start level (default to Memory if target is higher)
        self.start_bloom = "记忆"
        if BLOOM_MAP.get(self.target_bloom, 2) <= 0:
            self.start_bloom = self.target_bloom
            
        self.root = None
        self.iterations = config.get("iteration_num", 5)
        self.expand_width = config.get("expand_times", 3)
        self.c_puct = config.get("c_puct", 1.414)
        
        if self.logger:
            self.logger.info(f"MCTS Initialized: Target Bloom={self.target_bloom}, Start Bloom={self.start_bloom}")
            self.logger.info(f"Config: Iterations={self.iterations}, Expand Width={self.expand_width}, c_puct={self.c_puct}")

    def run(self):
        # 1. Initialize Root (Virtual Node)
        self.root = self._create_virtual_root()
        if self.logger:
            self.logger.info(f"Virtual Root Node Created. Target: {self.target_bloom}")
        
        # 2. Search Loop
        for i in range(self.iterations):
            print(f"Iteration {i+1}/{self.iterations}")
            if self.logger:
                self.logger.info(f"\n--- Iteration {i+1}/{self.iterations} ---")
            
            node = self._select(self.root)
            
            # If not terminal (not reached target bloom), expand
            # Check if current node is virtual root OR not reached target
            if node.is_virtual_root() or not is_bloom_reached(node.bloom_level, self.target_bloom):
                if node.is_leaf():
                    self._expand(node)
                    # If expanded, pick one child to simulate
                    if node.children:
                        # Simple strategy: pick first (could be random)
                        node = node.children[0] 
                        if self.logger:
                            self.logger.info(f"Selected new child for simulation: {node.bloom_level}")
            else:
                if self.logger:
                    self.logger.info("Selected node reached target bloom, skipping expansion.")
            
            # Simulate (Rollout)
            reward = self._simulate(node)
            
            # Backpropagate
            self._backpropagate(node, reward)
            
        return self._get_best_path()

    def _create_virtual_root(self) -> PathNode:
        # Virtual root has no content, just a marker
        return PathNode(thought="", question="", bloom_level="Virtual Root")

    def _create_initial_node(self) -> PathNode:
        # DEPRECATED: merged into _expand
        pass

    def _select(self, node: PathNode) -> PathNode:
        path = []
        while not node.is_leaf():
            # Log UCT scores for debugging
            if self.logger:
                self.logger.info(f"Selecting from {len(node.children)} children of [{node.bloom_level}]")
                for c in node.children:
                    self.logger.info(f"  - Child [{c.bloom_level}]: Visits={c.visits}, Value={c.value:.2f}, UCT={c.uct_score(c_puct=self.c_puct):.2f}")
            
            # UCT Selection
            best_child = max(node.children, key=lambda c: c.uct_score(c_puct=self.c_puct))
            node = best_child
            path.append(node.bloom_level)
            
        if self.logger:
            self.logger.info(f"Selection Path: {' -> '.join(path)}")
            self.logger.info(f"Selected Leaf Node: [{node.bloom_level}] {node.question[:30]}...")
            
        return node

    def _expand(self, node: PathNode):
        # Determine next bloom level
        if node.is_virtual_root():
            next_bloom = self.start_bloom
            context_block = ""
            next_stage_desc = "第一步（基础题目）"
            progression_desc = f"请设计一道符合{next_bloom}层级的题目，作为学习的起点。"
            coherence_desc = "作为起始题目，应紧扣教学目标中的核心概念。"
        else:
            next_bloom = get_next_bloom(node.bloom_level)
            if not next_bloom:
                if self.logger:
                    self.logger.info("Cannot expand: Reached max bloom level")
                return
            
            context_block = f"""
【上一道题目信息】
Bloom层级：{node.bloom_level}
题目内容：
{node.question}
解题思路：
{node.thought}
"""
            next_stage_desc = "下一阶段题目"
            progression_desc = f"新题目必须在上一题的基础上增加难度或深度，体现从'{node.bloom_level}'到'{next_bloom}'的跨越。"
            coherence_desc = "新题目应与上一题在情境或逻辑上有一定关联，让学生感觉到知识的自然延伸。"
            
        if self.logger:
            self.logger.info(f"Expanding node [{node.bloom_level}] -> Next Level: [{next_bloom}]")
        
        print(f"Expanding node: {node.bloom_level} -> {next_bloom}")
        
        prompt = path_generation_prompt.format(
            concepts=json.dumps(self.needs["concepts"], ensure_ascii=False),
            core_ability=self.needs["core_ability"],
            target_bloom=self.target_bloom,
            context_block=context_block,
            next_stage_desc=next_stage_desc,
            next_bloom=next_bloom,
            progression_desc=progression_desc,
            coherence_desc=coherence_desc
        )
        
        # Generate multiple candidates
        for k in range(self.expand_width):
            response = self.llm.generate(prompt)
            thought = extract_xml_tag(response, "thought")
            question = extract_xml_tag(response, "question")
            
            if thought and question:
                child = PathNode(thought, question, next_bloom, parent=node)
                node.children.append(child)
                if self.logger:
                    self.logger.info(f"  Generated Child {k+1}: {question[:50]}...")

    def _simulate(self, node: PathNode) -> float:
        if self.logger:
            self.logger.info(f"Simulating (Rollout) from node: [{node.bloom_level}]")
            
        # Rollout to completion
        current_node = node
        
        path_so_far = node.get_path()
        path_str = self._format_path_for_prompt(path_so_far)
        
        full_path_str = path_str
        completion_part = ""
        
        if not is_bloom_reached(current_node.bloom_level, self.target_bloom):
            if self.logger:
                self.logger.info(f"Node not at target ({self.target_bloom}), performing LLM rollout...")
            
            prompt = path_completion_prompt.format(
                existing_path=path_str,
                concepts=json.dumps(self.needs["concepts"], ensure_ascii=False),
                target_bloom=self.target_bloom
            )
            completion = self.llm.generate(prompt)
            full_path_str = path_str + "\n" + completion
            completion_part = completion
            
            if self.logger:
                self.logger.info("Rollout Completion Generated:")
                self.logger.info(completion[:200] + "..." if len(completion) > 200 else completion)
        else:
            if self.logger:
                self.logger.info("Node already at target bloom, no rollout needed.")
            
        # Evaluate
        eval_prompt = path_evaluation_prompt.format(
            concepts=json.dumps(self.needs["concepts"], ensure_ascii=False),
            core_ability=self.needs["core_ability"],
            target_bloom=self.target_bloom,
            path_content=full_path_str
        )
        
        eval_response = self.eval_llm.generate(eval_prompt)
        score = self._parse_score(eval_response)
        
        if self.logger:
            self.logger.info(f"Evaluation Score: {score}")
            self.logger.info(f"Evaluation Details: {eval_response}")
            
        return score

    def _backpropagate(self, node: PathNode, reward: float):
        if self.logger:
            self.logger.info(f"Backpropagating reward {reward}...")
            
        while node:
            node.visits += 1
            node.value += reward
            node = node.parent


    def _get_best_path(self):
        # 1. Collect all leaf nodes that have reached the target bloom level
        target_leaves = []
        
        def collect_target_leaves(node):
            if not node.children:  # Is a leaf
                if is_bloom_reached(node.bloom_level, self.target_bloom):
                    target_leaves.append(node)
                return
            
            for child in node.children:
                collect_target_leaves(child)
                
        collect_target_leaves(self.root)
        
        # 2. If we found valid target leaves, pick the best one
        # Strategy: Pick the leaf with the highest average value (quality)
        if target_leaves:
            best_leaf = max(target_leaves, key=lambda n: n.value / n.visits if n.visits > 0 else 0)
            
            # Trace back from best leaf to root
            path = []
            curr = best_leaf
            while curr:
                path.append(curr)
                curr = curr.parent
            return path[::-1] # Reverse to get root -> leaf
            
        # 3. Fallback: If no target leaf found (search didn't finish), use old greedy strategy
        # Start from root, pick most visited child at each step
        node = self.root
        path = [node]
        while node.children:
            node = max(node.children, key=lambda c: c.visits)
            path.append(node)
        return path

    def _format_path_for_prompt(self, path_nodes: List[PathNode]) -> str:
        res = ""
        for i, node in enumerate(path_nodes):
            res += f"Step {i+1}: [{node.bloom_level}]\n"
            res += f"Question: {node.question}\n\n"
        return res

    def _parse_score(self, response: str) -> float:
        try:
            # Try to find json block
            match = re.search(r"```json(.*?)```", response, re.DOTALL)
            if match:
                json_str = match.group(1)
            else:
                json_str = response
            
            data = json.loads(json_str)
            return float(data.get("total_score", 0))
        except:
            # Fallback extract number
            numbers = re.findall(r"total_score\":\s*(\d+(\.\d+)?)", response)
            if numbers:
                return float(numbers[0][0])
            return 5.0 # Default fallback
