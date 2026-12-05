"""Verify Commit 4 spoiler removal, schema preservation, and blind-review pack integrity."""
import hashlib
import json
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
env_pkg = types.ModuleType("agent_system.environments")
env_pkg.__path__ = [str(ROOT / "agent_system" / "environments")]
sys.modules.setdefault("agent_system.environments", env_pkg)
_verl_stub = types.ModuleType("verl")
_verl_stub.DataProto = object
sys.modules.setdefault("verl", _verl_stub)

from agent_system.memory.experience_updater import ExperienceUpdater
from agent_system.memory.alfworld_reflector_v3 import build_alfworld_v3_analysis_prompt
from agent_system.memory.webshop_reflector_v3 import build_webshop_v3_analysis_prompt

FORBIDDEN_ALF_SPOILERS = (
    "use desklamp",
    "leaving the first placed copy untouched",
    "mug` vs `cup",
    "pan` vs `pot",
    "diningtable",
    "bathtubbasin",
    "heat ... with microwave",
    "clean ... with sinkbasin",
    "cool ... with fridge",
)
FORBIDDEN_WS_SPOILERS = (
    "rank-1 traps",
    "default-variant titles",
    "0-result query refinement",
    "coded variant labels",
)

u = ExperienceUpdater.__new__(ExperienceUpdater)
u.max_new_task_experiences = 2
u.max_new_step_experiences = 2
u.max_new_experiences_per_update = 4

p_alf = build_alfworld_v3_analysis_prompt(u, [], {"task_experiences": [], "step_experiences": []}, 1)
p_ws = build_webshop_v3_analysis_prompt(u, [], {"task_experiences": [], "step_experiences": []}, 1)

for s in FORBIDDEN_ALF_SPOILERS:
    assert s.lower() not in p_alf.lower(), f"Found spoiler in ALFWorld prompt: {s}"
for s in FORBIDDEN_WS_SPOILERS:
    assert s.lower() not in p_ws.lower(), f"Found spoiler in WebShop prompt: {s}"

# Schema contract checks ("action", "replaces_id", exact task_type enums)
assert "- action:" in p_alf and '"operation"' not in p_alf
assert '"action": "add"' in p_ws and '"operation"' not in p_ws
assert "pick_clean_then_place_in_recep" in p_alf

pack = json.loads((ROOT / "docs/commit4_blind_review_pack.json").read_text("utf-8"))
pack_dump = json.dumps(pack).lower()
for leak_tok in ("with_spoilers", "spoiler_free", "true_arm", "_secret"):
    assert leak_tok not in pack_dump, f"Unblinding token leaked: {leak_tok}"
assert len(pack["window_runs"]) == 10
print(json.dumps({
    "alfworld_spoilers_removed": len(FORBIDDEN_ALF_SPOILERS),
    "webshop_spoilers_removed": len(FORBIDDEN_WS_SPOILERS),
    "window_runs": len(pack["window_runs"]),
    "total_blind_cards": len(pack["blind_cards"]),
    "cards_citing_both_sides_succeeded": sum(1 for c in pack["blind_cards"] if c["cites_both_sides_succeeded_pair"]),
    "sealed_key_sha256": pack["sealed_key_sha256"],
}, indent=2))
