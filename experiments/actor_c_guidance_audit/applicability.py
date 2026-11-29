"""Flag explicit applicability conflicts using only cards and restored state."""

import re


def conflicts(case, restored):
    before = restored["states"][-1]
    hits = []
    for card in case["added"]:
        trigger = card.get("trigger", "").lower()
        recommendation = card.get("recommended_action", "").lower()
        reason = None
        if case["domain"] == "webshop":
            if "initial search page" in trigger and before["page_name"] != "init":
                reason = "Card requires the initial page and the restored page is internal"
            elif "formulating a search query" in trigger and "search[" in recommendation:
                if not before["available_actions"]["has_search_bar"]:
                    reason = "Card prescribes search while the restored page has no search bar"
        else:
            pickup = re.search(r"You pick up the (.+?) from ", before["obs"])
            if pickup:
                instance = pickup[1]
                kind = re.sub(r" \d+$", "", instance)
                goal_head = re.split(r"\s+(?:in|on|under|and)\s+", case["question"].lower(), maxsplit=1)[0]
                matches_goal = re.search(rf"(?<![\w]){re.escape(kind.lower())}(?![\w])", goal_head)
                if matches_goal and ("type does not match" in trigger or "no exact matching target object is currently held" in trigger):
                    reason = "The restored observation confirms pickup of the requested object type"
                processes = ("heat", "cool", "clean")
                for process in processes:
                    if f"confirmed {process}ing" in trigger or f"confirms successful {process}ing" in trigger:
                        if not any(f"{process} {instance.lower()} with " in turn["action"].lower()
                                   for turn in case["prefix"]):
                            reason = f"Card assumes completed {process}ing and the prefix contains no such action for this object"
        if reason:
            hits.append({"experience_id": card["experience_id"], "reason": reason})
    return hits
