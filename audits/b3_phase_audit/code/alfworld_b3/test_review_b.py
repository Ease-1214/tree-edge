"""B batch: evidence/provenance regression and historical prompt replay (no LLM calls)."""
import collections
import copy
import importlib
import json
from pathlib import Path
import sys

import pytest
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DOMAIN = "alfworld" if "alfworld" in ROOT.name else "webshop"
REF = importlib.import_module("agent_system.memory." + DOMAIN + "_reflector_v3")
from agent_system.memory.phase_reflector_evidence import format_phase_example, validated_source_indices
from agent_system.tree.edge_fork_adapter import edge_search_examples_from_forks
from agent_system.tree.reflector_selection_v3 import select_window_reflector_contrasts

def example():
    anchor = "anchor " + "attribute " * 80 + "required size XL"
    common = {"experience_id":"task1", "trigger":"shopping or holding target", "recommended_action":"common advice"}
    t = {"depth":1,"node_id":"shared","action":"shared-action","observation":anchor}
    return {"task":"do task", "task_type":"item_page" if DOMAIN=="webshop" else "pick_heat_then_place_in_recep",
        "fork_id":"f", "fork_depth":2, "anchor_obs":anchor, "winner_side":"right",
        "left_subtree_rate":0., "right_subtree_rate":0.,
        "common_task_experience":[common], "added_experiences":[{"experience_id":"s1","recommended_action":"new guidance"}],
        "phase_comparison":{"criterion":"local_phase","left_phase_completed":False,"right_phase_completed":True,
                            "left_phase_steps":10,"right_phase_steps":2,
                            "better_leaf_terminal_reward":0.,"worse_leaf_terminal_reward":0.},
        "success_turns":[t, {"depth":2,"action":"advance", "observation":"unique successful outcome",
                         "experience_ids":["task1","s1"],"step_experiences":["new guidance"]},
                         {"depth":3,"action":"finish", "observation":"later outcome",
                          "experience_ids":["task1","s2"],"step_experiences":["later guidance"]}],
        "failed_turns":[t, {"depth":2,"action":"loop","observation":anchor}]}

def test_complete_evidence_and_local_terminal_separation():
    e=example()
    p=format_phase_example(1,e,{},domain=DOMAIN)
    assert e["anchor_obs"] in p and p.count(e["anchor_obs"])==1
    assert p.count("shared-action")==1 and "same observation O" in p
    for x in ["common advice","new guidance","later guidance","unique successful outcome",
              "later outcome","local_phase","right_phase_completed","LEFT terminal subtree value=0.0000",
              "Later phases (context only","RIGHT"]:
        assert x in p
    fail=dict(e,contrast_source="zero_success_failure")
    assert "not a verified successful alternative" in format_phase_example(1,fail,{},domain=DOMAIN)

def test_adapter_and_source_indices():
    e=example()
    f=dict(e, data_source=e["task_type"], fork_observation=e["anchor_obs"],
           common_search_history=[], source_leaf_ids=["a","b"], admissible_actions=["advance","loop"])
    mapped=edge_search_examples_from_forks([f])[0]
    assert mapped["phase_comparison"]==e["phase_comparison"]
    assert mapped["admissible_actions"]==["advance","loop"]
    assert validated_source_indices({"source_examples":[1,1]},[e])==[1]
    for ids in ([],[0],[2],[True],[1,2],["1"]):
        assert validated_source_indices({"source_examples":ids},[e])==[]
    rule={"experience_type":"step","task_type":"item_page" if DOMAIN=="webshop" else "general",
          "phase_scope":"pick","trigger":"target held","recommended_action":"follow valid next requirement",
          "retrieval_text":"current condition","source_examples":[1],"action":"add"}
    post=getattr(REF,"postprocess_"+DOMAIN+"_v3_experiences")
    assert len(post([rule],[mapped]))==1
    for ids in ([],[2],[True],[1,2]):
        assert post([dict(rule,source_examples=ids)],[mapped])==[]

def test_four_depth_budget():
    candidates=[]
    for d in range(1,5):
        for i in range(5):
            candidates.append({"fork_id":f"{d}:{i}","task":f"task {d} {i}","data_source":"scope","fork_depth":d,
                 "left_action":"<action>go left</action>","right_action":"<action>go right</action>",
                 "left_subtree_rate":1.,"right_subtree_rate":0.,"winner_side":"left",
                 "contrast_source":"noexp_fork"})
    picked=select_window_reflector_contrasts(candidates,k=16,per_bucket=4,natural_phase_buckets=True,include_positive_rescues=True)
    assert collections.Counter(x["fork_depth"] for x in picked)=={1:4,2:4,3:4,4:4}
    picked=select_window_reflector_contrasts(candidates,k=10,per_bucket=4,natural_phase_buckets=True,include_positive_rescues=True)
    assert len(picked)==10

def test_real_archive_replay():
    from agent_system.memory.experience_updater import ExperienceUpdater
    oldroot=ROOT.parent/ROOT.name.replace("review-b3-","review-a-")
    # Load original formatter as sibling package so relative imports are resolved.
    import importlib.util as iu
    spec=iu.spec_from_file_location("agent_system.memory.review_a_original",oldroot/"agent_system"/"memory"/(DOMAIN+"_reflector_v3.py"))
    old=iu.module_from_spec(spec)
    spec.loader.exec_module(old)
    archive=(ROOT/"audit_inputs") if DOMAIN=="alfworld" else ROOT.parent/"webshop-phase-tree-1.5b-binary-unified-150s-2x3090-251-20261129"/"checkpoints"
    files=sorted(archive.glob("reflector_submitted_step*.json"))
    assert files
    tok=Tokenizer.from_file("/home/zehao/model/Qwen2.5-1.5B-Instruct/tokenizer.json")
    updater=ExperienceUpdater.__new__(ExperienceUpdater)
    updater.max_new_experiences_per_update=3
    updater.max_new_experiences=3
    updater.max_new_task_experiences=1
    updater.max_new_step_experiences=2
    old_build=getattr(old,"build_"+DOMAIN+"_v3_analysis_prompt")
    new_build=getattr(REF,"build_"+DOMAIN+"_v3_analysis_prompt")
    old_post=getattr(old,"postprocess_"+DOMAIN+"_v3_experiences")
    new_post=getattr(REF,"postprocess_"+DOMAIN+"_v3_experiences")
    stats=collections.Counter()
    old_lens=[]; new_lens=[]; worst=None
    for path in files:
        x=json.loads(path.read_text())
        es=x.get("edge_examples") or []
        if not es: continue
        stats["windows"]+=1; stats["examples"]+=len(es)
        # Bank omitted: these are evidence-only prompt lengths, not total API usage.
        p0=old_build(updater,es,{},1); p1=new_build(updater,es,{},1)
        old_lens.append(len(tok.encode(p0).ids)); new_lens.append(len(tok.encode(p1).ids))
        if worst is None or new_lens[-1]>worst[0]: worst=(new_lens[-1],path.name)
        for i,e in enumerate(es,1):
            p=format_phase_example(i,e,{},domain=DOMAIN)
            stats["anchors"]+=bool(e.get("anchor_obs"))
            if e.get("contrast_source")!="zero_success_failure" and e.get("anchor_obs"):
                assert e["anchor_obs"] in p, (path.name,i)
                stats["paired_anchors_preserved"]+=1
            if e.get("common_task_experience"):
                stats["common_task"]+=1
                assert "Common earlier task experience:" in p
            for t in (e.get("success_turns") or [])+(e.get("failed_turns") or []):
                obs=t.get("observation") or t.get("obs") or ""
                if obs: assert obs in p, (path.name,i, "missing observation")
            assert f"Example {i}:" in p1
        raw=x.get("raw_response") or ""
        parsed=updater._parse_experiences_response(raw)
        a=old_post(copy.deepcopy(parsed),es); b=new_post(copy.deepcopy(parsed),es)
        stats["raw_rules"]+=len(parsed);stats["A_rules"]+=len(a);stats["B_rules"]+=len(b)
        assert len(b)<=len(a)
    report={**stats,"old_prompt_tokens_proxy_max":max(old_lens),"new_prompt_tokens_proxy_max":max(new_lens),
            "old_prompt_tokens_proxy_mean":round(sum(old_lens)/len(old_lens),1),
            "new_prompt_tokens_proxy_mean":round(sum(new_lens)/len(new_lens),1),"worst_window":worst,
            "tokenizer":"Qwen2.5 tokenizer proxy; excludes bank; not reflector exact tokenizer"}
    (ROOT/"audit_review_b_results.json").write_text(json.dumps(report,indent=2))
    print("B_AUDIT",json.dumps(report))
