import json
from types import SimpleNamespace
import pytest

from agent_system.memory.experience_memory import ExperienceMemory
from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.tree.training import (
    QuestionEvidence,
    restore_tree_state,
    save_tree_checkpoint,
    write_new_experiences,
)


def _make_memory(tmp_path):
    mem = ExperienceMemory(
        experiences_json_path=str(tmp_path / "empty.json"),
        load_initial_experiences=False,
    )
    mem.upsert_experience_groups(
        task_experiences=[
            {
                "experience_id": "task_000001",
                "task_type": "comparison",
                "when_to_apply": "The question compares two entities by date or count.",
                "principle": "Retrieve values separately and compare.",
                "avoid_action": "Comparing one side only",
                "retrieval_obs": "The question compares two entities by date or count.",
                "utility": -0.012,
                "retrieval_count": 200,
                "created_at_step": 0,
            },
            {
                "experience_id": "task_000002",
                "task_type": "direct_retrieval",
                "when_to_apply": "The question asks who played a named character in a film.",
                "principle": "Search character and film together.",
                "avoid_action": "Guessing",
                "retrieval_obs": "The question asks who played a named character in a film.",
                "utility": -0.0002,
                "retrieval_count": 400,
                "created_at_step": 0,
            },
            {
                "experience_id": "task_000003",
                "task_type": "temporal",
                "when_to_apply": "The question asks for a release year.",
                "principle": "Verify the primary release date.",
                "avoid_action": "Using filming year",
                "retrieval_obs": "The question asks for a release year.",
                "utility": 0.014,
                "retrieval_count": 300,
                "created_at_step": 0,
            },
            {
                "experience_id": "task_000004",
                "task_type": "temporal",
                "when_to_apply": "A brand new rule with few exposures.",
                "principle": "Check exact timeline.",
                "avoid_action": "",
                "retrieval_obs": "A brand new rule with few exposures.",
                "utility": -0.025,
                "retrieval_count": 12,
                "created_at_step": 15,
            },
        ],
        step_experiences=[
            {
                "experience_id": "step_000001",
                "task_type": "entity_attribute_lookup",
                "when_to_apply": "A casting passage pairs a character name with a role.",
                "principle": "Extract that character name.",
                "avoid_action": "",
                "retrieval_obs": "A casting passage pairs a character name with a role.",
                "utility": -0.015,
                "retrieval_count": 500,
                "created_at_step": 0,
            },
        ],
    )
    return mem


def test_format_utility_deadzone_and_prompt_omits_count(tmp_path):
    mem = _make_memory(tmp_path)
    assert ExperienceUpdater.format_utility_for_prompt({"utility": -0.012, "retrieval_count": 200}) == "u=-0.012"
    assert ExperienceUpdater.format_utility_for_prompt({"utility": -0.005, "retrieval_count": 30}) == "u=-0.005"
    assert ExperienceUpdater.format_utility_for_prompt({"utility": -0.0049, "retrieval_count": 500}) == "u=0.000"
    assert ExperienceUpdater.format_utility_for_prompt({"utility": 0.0049, "retrieval_count": 500}) == "u=0.000"
    assert ExperienceUpdater.format_utility_for_prompt({"utility": 0.014, "retrieval_count": 300}) == "u=+0.014"
    assert ExperienceUpdater.format_utility_for_prompt({"utility": -0.025, "retrieval_count": 12}) == "u=0.000"

    updater = ExperienceUpdater(api_key="dummy", base_url="http://127.0.0.1:9/v1", model="dummy")
    prompt = updater._build_search_analysis_prompt([], mem.experiences, 1)
    assert "[task_000001; comparison | u=-0.012]" in prompt
    assert "[task_000002; direct_retrieval | u=0.000]" in prompt
    assert "[task_000003; temporal | u=+0.014]" in prompt
    assert "[task_000004; temporal | u=0.000]" in prompt
    assert "[step_000001; entity_attribute_lookup | u=-0.015]" in prompt
    # Exposure count n= must NOT be shown in EXISTING EXPERIENCES
    assert "n=200" not in prompt
    assert "n=500" not in prompt
    assert "observed recent pass-rate delta u" in prompt
    assert 'action="replace"' in prompt


def test_parse_replace_and_legacy_add_backward_compat():
    updater = ExperienceUpdater(api_key="dummy", base_url="http://127.0.0.1:9/v1", model="dummy")
    raw = json.dumps([
        {
            "action": "replace",
            "replaces_id": "step_000001",
            "experience_type": "step",
            "trigger": "A casting passage lists performers and characters.",
            "recommended_action": "Return the performer when asked who plays the role.",
            "avoid_action": "Reversing actor and character",
            "task_type": "entity_attribute_lookup",
            "retrieval_text": "A casting passage lists performers and characters.",
            "source_examples": [1],
        },
        {
            "experience_type": "task",
            "trigger": "Legacy add item without action field.",
            "recommended_action": "Search cleanly.",
            "avoid_action": "",
            "task_type": "direct_retrieval",
            "retrieval_text": "Legacy add item without action field.",
            "source_examples": [2],
        },
    ])
    parsed = updater._parse_experiences_response(raw)
    assert len(parsed) == 2
    assert parsed[0]["action"] == "replace"
    assert parsed[0]["replaces_id"] == "step_000001"
    assert parsed[1]["action"] == "add"
    assert parsed[1]["replaces_id"] is None


def test_write_new_experiences_valid_replace_deletes_old_and_resets_new_id(tmp_path):
    mem = _make_memory(tmp_path)
    additions = [
        {
            "action": "replace",
            "replaces_id": "step_000001",
            "experience_type": "step",
            "trigger": "A casting passage lists performers and characters.",
            "recommended_action": "Return the performer when asked who plays the role.",
            "avoid_action": "Reversing actor and character",
            "task_type": "entity_attribute_lookup",
            "retrieval_text": "A casting passage lists performers and characters.",
            "evidence": {"source_traj_uids": ["q1"]},
        },
        {
            "action": "add",
            "replaces_id": None,
            "experience_type": "task",
            "trigger": "The question asks which country contains two named towns.",
            "recommended_action": "Identify each town and verify their containing country.",
            "avoid_action": "Assuming same country without checking both",
            "task_type": "location_chain",
            "retrieval_text": "The question asks which country contains two named towns.",
            "evidence": {"source_traj_uids": ["q2"]},
        },
    ]
    res = write_new_experiences(mem, additions, step=25)
    assert res["bank/replaced"] == 1
    assert res["reflector/replaced_step"] == 1
    assert res["reflector/replaced_task"] == 0
    assert res["bank/added"] == 1
    assert res["reflector/added_task"] == 1
    assert res["reflector/skipped_invalid_replace"] == 0

    # Old ID deleted and never reused (new ID must be step_000002)
    step_ids = [e["experience_id"] for e in mem.experiences["step_experiences"]]
    assert "step_000001" not in step_ids
    assert step_ids == ["step_000002"]
    new_step = mem.experiences["step_experiences"][0]
    assert new_step["utility"] == 0.0
    assert new_step["retrieval_count"] == 0
    assert new_step["created_at_step"] == 25
    assert new_step["replaced_from"] == "step_000001"
    assert new_step["replaced_old_utility"] == pytest.approx(-0.015)
    assert "action" not in new_step and "replaces_id" not in new_step


def test_write_new_experiences_skips_invalid_replaces_without_side_by_side_dups(tmp_path):
    mem = _make_memory(tmp_path)
    before_task = len(mem.experiences["task_experiences"])
    before_step = len(mem.experiences["step_experiences"])
    invalid_batch = [
        # 1. Near-zero utility (-0.0002 > -0.005) -> MUST be skipped, no twin added!
        {
            "action": "replace",
            "replaces_id": "task_000002",
            "experience_type": "task",
            "trigger": "The question asks who plays a named character in a work.",
            "recommended_action": "Search character and work.",
            "avoid_action": "",
            "task_type": "direct_retrieval",
            "retrieval_text": "The question asks who plays a named character in a work.",
        },
        # 2. Positive utility (+0.014) -> skipped
        {
            "action": "replace",
            "replaces_id": "task_000003",
            "experience_type": "task",
            "trigger": "Rewritten temporal rule.",
            "recommended_action": "Search year.",
            "avoid_action": "",
            "task_type": "temporal",
            "retrieval_text": "Rewritten temporal rule.",
        },
        # 3. Low exposure (n=12 < 30) -> skipped
        {
            "action": "replace",
            "replaces_id": "task_000004",
            "experience_type": "task",
            "trigger": "Rewritten low-n rule.",
            "recommended_action": "Search timeline.",
            "avoid_action": "",
            "task_type": "temporal",
            "retrieval_text": "Rewritten low-n rule.",
        },
        # 4. Cross-pool (task_000001 replaced as step) -> skipped
        {
            "action": "replace",
            "replaces_id": "task_000001",
            "experience_type": "step",
            "trigger": "Cross-pool attempt.",
            "recommended_action": "Do something.",
            "avoid_action": "",
            "task_type": "comparison",
            "retrieval_text": "Cross-pool attempt.",
        },
        # 5. Nonexistent ID -> skipped
        {
            "action": "replace",
            "replaces_id": "task_999999",
            "experience_type": "task",
            "trigger": "Ghost ID attempt.",
            "recommended_action": "Do something.",
            "avoid_action": "",
            "task_type": "comparison",
            "retrieval_text": "Ghost ID attempt.",
        },
    ]
    res = write_new_experiences(mem, invalid_batch, step=25)
    assert res["bank/replaced"] == 0
    assert res["bank/added"] == 0
    assert res["reflector/skipped_invalid_replace"] == 5
    assert len(mem.experiences["task_experiences"]) == before_task
    assert len(mem.experiences["step_experiences"]) == before_step
    assert mem.find_experience_by_id("task_000002")[1] is not None


def test_duplicate_target_in_same_batch_only_replaces_once(tmp_path):
    mem = _make_memory(tmp_path)
    batch = [
        {
            "action": "replace",
            "replaces_id": "task_000001",
            "experience_type": "task",
            "trigger": "First sharper comparison rule.",
            "recommended_action": "Match exact subject and scope before comparing.",
            "avoid_action": "",
            "task_type": "comparison",
            "retrieval_text": "First sharper comparison rule.",
        },
        {
            "action": "replace",
            "replaces_id": "task_000001",
            "experience_type": "task",
            "trigger": "Second conflicting comparison rule.",
            "recommended_action": "Something else.",
            "avoid_action": "",
            "task_type": "comparison",
            "retrieval_text": "Second conflicting comparison rule.",
        },
    ]
    res = write_new_experiences(mem, batch, step=25)
    assert res["bank/replaced"] == 1
    assert res["reflector/skipped_invalid_replace"] == 1
    task_ids = [e["experience_id"] for e in mem.experiences["task_experiences"]]
    assert "task_000001" not in task_ids
    assert "task_000005" in task_ids
    assert "task_000006" not in task_ids


def test_resume_from_legacy_checkpoint_and_replace_watermark_safety(tmp_path):
    # Simulate saving a legacy global_step_20 checkpoint without replaced_from fields
    mem_src = _make_memory(tmp_path)
    ckpt_dir = tmp_path / "old_run" / "checkpoints" / "global_step_20"
    ckpt_dir.mkdir(parents=True)
    src_trainer = SimpleNamespace(
        global_steps=20,
        tree_evidence=QuestionEvidence(),
        envs=SimpleNamespace(retrieval_memory=mem_src),
    )
    save_tree_checkpoint(src_trainer, ckpt_dir)

    # Restore into a brand-new run directory via resume_mode="resume_path"
    mem_dst = ExperienceMemory(
        experiences_json_path=str(tmp_path / "empty2.json"),
        load_initial_experiences=False,
    )
    dst_trainer = SimpleNamespace(
        global_steps=20,
        _loaded_checkpoint_folder=str(ckpt_dir),
        config=SimpleNamespace(
            env={"tree_experience": {"enable": True}},
            trainer=SimpleNamespace(
                resume_mode="resume_path",
                resume_from_path=str(ckpt_dir),
                default_local_dir=str(tmp_path / "new_run" / "checkpoints"),
            ),
        ),
        envs=SimpleNamespace(retrieval_memory=mem_dst),
    )
    restore_tree_state(dst_trainer)
    assert len(mem_dst.experiences["task_experiences"]) == 4
    assert len(mem_dst.experiences["step_experiences"]) == 1

    # Perform replacement at step 25 on the resumed memory
    res = write_new_experiences(
        mem_dst,
        [
            {
                "action": "replace",
                "replaces_id": "task_000001",
                "experience_type": "task",
                "trigger": "Sharper comparison after resume.",
                "recommended_action": "Verify exact entity scope before comparing.",
                "avoid_action": "Comparing unrelated namesakes",
                "task_type": "comparison",
                "retrieval_text": "Sharper comparison after resume.",
            }
        ],
        step=25,
    )
    assert res["bank/replaced"] == 1
    assert mem_dst.find_experience_by_id("task_000001")[1] is None
    assert mem_dst.find_experience_by_id("task_000005")[1]["replaced_from"] == "task_000001"
