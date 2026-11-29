"""Load the archived implementation's pure functions without importing training."""

import ast
import hashlib
from pathlib import Path
import re
import runpy
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple


ORIGINAL = "Apply these tips silently if helpful; never mention, quote, or evaluate them in <think> or <action>."
REVISED = (
    "Treat the retrieved experiences as optional guidance. Apply them only when consistent with the task, "
    "current observations, and available actions; otherwise ignore them. Focus your reasoning on solving the task."
)


class Native:
    def __init__(self, repo, domain):
        root = Path(repo) / "agent_system"
        prompts = root / "environments" / "prompts" / f"{domain}.py"
        runner = root / "tree" / f"{domain}_phase_runner.py"
        projection = root / "environments" / "env_package" / domain / "projection.py"
        memory = root / "memory" / "experience_memory.py"
        self.domain = domain
        self.original = runpy.run_path(str(prompts))
        self.revised = dict(self.original)
        edited = [key for key in self.original if key.endswith("WITH_MEMORY")]
        if len(edited) != 2:
            raise ValueError(f"Unexpected template keys: {edited}")
        for key in edited:
            template = self.original[key]
            if template.count(ORIGINAL) != 1:
                raise ValueError(f"Unexpected guidance in {key}")
            self.revised[key] = template.replace(ORIGINAL, REVISED)
        global_names = dict(re=re, Any=Any, Dict=Dict, List=List, Optional=Optional, Tuple=Tuple)
        global_names[f"{domain.title()}BranchState"] = SimpleNamespace
        global_names.update(AlfWorldBranchState=SimpleNamespace, WebShopBranchState=SimpleNamespace)
        self.original.update(global_names)
        self.revised.update(global_names)
        function_names = {
            "build_alfworld_prompt", "format_alfworld_history", "detect_phase_milestone",
            "extract_milestone_object_instance", "matches_task_target_object",
            "matches_task_target_receptacle", "_norm_token", "_word_boundary_token_match",
            "_token_in_task", "infer_alfworld_milestone_phase", "build_webshop_prompt",
            "extract_webshop_task", "format_webshop_obs", "format_webshop_avail_actions",
            "parse_webshop_page_dedup_key", "detect_webshop_phase_transition",
        }
        tree = ast.parse(runner.read_text())
        nodes = [
            node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in function_names)
            or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and (node.targets[0].id.endswith("_RE") or "MILESTONE" in node.targets[0].id))
        ]
        for scope in (self.original, self.revised):
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(runner), "exec"), scope)
        klass = next(node for node in ast.parse(memory.read_text()).body
                     if isinstance(node, ast.ClassDef) and node.name == "ExperienceMemory")
        formatter = {"format_for_prompt", "_format_experience_section"}
        klass.decorator_list = []
        klass.bases = []
        klass.body = [node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name in formatter]
        if len(klass.body) != 2:
            raise ValueError("Missing original experience formatter")
        exec(compile(ast.Module(body=[klass], type_ignores=[]), str(memory), "exec"), global_names)
        self.formatter = global_names["ExperienceMemory"]()
        self.project = runpy.run_path(str(projection))[f"{domain}_projection"]
        self.sources = {str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (runner, prompts, projection, memory)}

    def observation(self, response, question):
        if self.domain == "alfworld":
            return response["obs"]
        return self.original["format_webshop_obs"](response["obs"], question)

    def milestone(self, response, case, seen):
        if self.domain != "alfworld" or response.get("done") and not response.get("won"):
            return None, seen
        obs = response["obs"]
        if response["won"]:
            return "terminal_success", seen
        mark = self.original["detect_phase_milestone"](
            obs, False, task_desc=case["question"], task_type=case["task_type"],
            seen_milestone_keys=seen, check_target_object=True,
        )
        if mark is None:
            return None, seen
        instance = self.original["extract_milestone_object_instance"](obs)
        if not instance and obs.strip().startswith("You turn on the "):
            instance = "lamp"
        two = case["task_type"] == "pick_two_obj_and_place" or re.search(r"\btwo\b", case["question"].lower())
        key = f"{mark}:{instance}" if two and instance else mark
        return mark, (*seen, key)

    def format_card(self, cards, phase):
        return self.formatter.format_for_prompt({f"{phase}_experiences": cards}).strip() if cards else ""

    def prompt(self, case, response, history, arm, added_active, history_length):
        task = case["common"]
        step = []
        if added_active and arm != "plain":
            if case["depth"] == 1:
                task = case["added"]
            else:
                step = case["added"]
        experience = "\n".join(filter(None, (self.format_card(task, "task"), self.format_card(step, "step"))))
        state = SimpleNamespace(
            question=case["question"], turns=len(history), history=history,
            current_obs=self.observation(response, case["question"]),
            admissible_actions=response.get("admissible_commands"),
            available_actions=response.get("available_actions"),
        )
        scope = self.revised if arm == "revised" else self.original
        return scope[f"build_{self.domain}_prompt"](
            state, experience_text=experience, history_length=history_length,
        )

    def action(self, raw, response):
        if self.domain == "alfworld":
            pool = response["admissible_commands"]
            actions, valid = self.project([raw], [pool])
            allowed = actions[0] in {item.strip().lower() for item in pool if item != "help"}
        else:
            actions, valid = self.project([raw])
            match = re.fullmatch(r"(search|click)\[(.+?)\]", actions[0], re.S)
            avail = response["available_actions"]
            allowed = bool(match and (
                (match[1] == "search" and avail["has_search_bar"] and match[2].strip())
                or (match[1] == "click" and match[2] != "search"
                    and match[2] in {item.lower() for item in avail["clickables"]})
            ))
        return actions[0], bool(valid[0]), allowed
