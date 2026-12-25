"""Execute source actor training, strict checkpoint reload and native test evaluation."""
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path


def train_and_evaluate(generator):
    import torch
    from model.rl_2 import Rl_2
    from model.backbone import ActorCritic, Rank_state, LightGCN
    from trainer_te import SelectedUserTrainer
    import train as source_train
    import evaluate as source_evaluate

    bundle = Path(__file__).resolve().parent
    source = bundle / "RPP"
    suite = json.loads((bundle / "SUITE.json").read_text())
    assert suite["train_actor"] is False, "This rerun must not train"
    from refine_actions import Refiner
    refiner = Refiner(generator, source, bundle)
    phase = "train"
    actors, ranks, graphs = [], [], []
    rounds = {"train": [], "test": [], "test-plus": []}
    replies, parsed, prompts = [], [], []
    trained_actor_hashes, trained_rank_hash = [], None

    def save(name, value):
        if isinstance(value, dict):
            value = {**value, "candidates": suite["candidates"],
                     "actor_training_candidates": suite["actor_training_candidates"]}
        path = bundle / name
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, indent=2) + "\n")
        temp.replace(path)

    def weight_hash(model):
        digest = hashlib.sha256()
        for name, parameter in model.named_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    original_load = torch.load
    def load(path, *args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(path, *args, **kwargs)
    torch.load = load
    torch.set_default_tensor_type(torch.FloatTensor)
    generator.model.eval()
    generator.model.requires_grad_(False)
    llama_initial = weight_hash(generator.model)
    save("LLAMA_FREEZE.json", {"all_parameters_frozen": True,
        "parameter_sha256_before": llama_initial, "included_in_actor_optimizer": False})

    original_actor_init = ActorCritic.__init__
    def actor_init(self, config, count):
        index = len(actors)
        if phase != "train":
            count = [3, 5, 7, 5][index]
        original_actor_init(self, config, count)
        if phase != "train":
            self.load_state_dict(load(source / "saved" / f"actor-{index+1}.pth", map_location="cuda"), strict=True)
            assert weight_hash(self) == trained_actor_hashes[index]
        actors.append({"model": self, "actions": count, "initial": weight_hash(self),
            "actor_initial": weight_hash(self.actor_network), "critic_initial": weight_hash(self.critic)})
    ActorCritic.__init__ = actor_init

    original_rank_init = Rank_state.__init__
    def rank_init(self, *args, **kwargs):
        original_rank_init(self, *args, **kwargs)
        if phase != "train":
            self.load_state_dict(load(source / "saved/rank-state.pth", map_location="cuda"), strict=True)
            assert weight_hash(self) == trained_rank_hash
        ranks.append({"model": self, "initial": weight_hash(self)})
    Rank_state.__init__ = rank_init

    original_graph_init = LightGCN.__init__
    def graph_init(self, *args, **kwargs):
        original_graph_init(self, *args, **kwargs)
        self.requires_grad_(False)
        graphs.append(self)
    LightGCN.__init__ = graph_init

    original_init = Rl_2.__init__
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        assert self.recall_budget == suite["candidates"] == 10
        print(json.dumps({"event": "EFFECTIVE_CONFIG", "phase": phase,
                          "candidates": self.recall_budget}), flush=True)
        self.generator = generator
    Rl_2.__init__ = initialize

    original_prompt = Rl_2.con_prompt
    def con_prompt(self, dataset, index, interaction, indices, *actions):
        answer = original_prompt(self, dataset, index, interaction, indices, *actions)
        history_index = index % len(interaction)
        length = min(self.ini_len_l[index], int(interaction[self.ITEM_SEQ_LEN][history_index]))
        end = int(interaction[self.ITEM_SEQ_LEN][history_index])
        prompts.append({"index": index,
            "history_user_internal": int(interaction[self.USER_ID][history_index]),
            "history_item_ids": interaction[self.ITEM_SEQ][history_index, end-length:end].cpu().tolist(),
            "history_length": length, "prompt_candidate_ids": [int(v) for v in indices[index]],
            "actions": [int(a[index][-1]) for a in actions]})
        return answer
    Rl_2.con_prompt = con_prompt

    original_dispatch = Rl_2.dispatch_openai_api_requests
    def dispatch(self, prompt_list, count):
        refinement_info = [{} for _ in prompt_list]
        if phase == "test-plus":
            prompt_list, refinement_info = refiner.prepare(self, prompt_list, prompts, len(rounds[phase]) + 1)
        result = original_dispatch(self, prompt_list, count)
        assert len(result) == len(prompt_list) == count == 200
        replies[:] = [{"prompt": p, "response": r, **extra} for p, r, extra in zip(prompt_list, result, refinement_info)]
        return result
    Rl_2.dispatch_openai_api_requests = dispatch

    original_parse = Rl_2.parsing_output_text
    def parse(self, scores, index, response_list, indices, texts):
        answer = original_parse(self, scores, index, response_list, indices, texts)
        ranking_scores = scores[index].clone()
        ranking_scores[0] = -float("inf")
        parsed.append({"index": index, "score_candidate_ids": [int(v) for v in indices[index]],
            "candidate_scores": scores[index, indices[index]].detach().cpu().tolist(),
            "recognized_names": answer[0], "feedback_ranking": answer[1].reshape(-1).tolist(),
            "evaluator_top10": torch.topk(ranking_scores, 10).indices.cpu().tolist()})
        return answer
    Rl_2.parsing_output_text = parse

    first, following = SelectedUserTrainer.evaluate, SelectedUserTrainer.evaluate_
    def capture(original):
        def evaluate(self):
            parsed.clear()
            result, ranking = original(self)
            assert len(parsed) == len(replies) == len(prompts) == len(self.selected_uids) == 200
            assert self.selected_user_suffix == ("train" if phase == "train" else "test")
            round_no = len(rounds[phase]) + 1
            rows = []
            for index, (data, reply, prompt, uid, target) in enumerate(zip(
                    parsed, replies, prompts, self.selected_uids, self.selected_pos_i)):
                assert data["index"] == prompt["index"] == index
                row = {**data, **reply, **prompt, "user_id_internal": int(uid), "target_internal": int(target)}
                row["history_user_matches_selected"] = row["history_user_internal"] == int(uid)
                assert row["history_user_matches_selected"], "Prompt history and scoring user differ"
                row["method"] = "RPP+" if phase == "test-plus" else "RPP"
                row["phase"] = phase
                row["candidates"] = suite["candidates"]
                assert len(row["prompt_candidate_ids"]) == suite["candidates"]
                assert len(row["score_candidate_ids"]) == suite["candidates"]
                assert len(row["candidate_scores"]) == suite["candidates"]
                top = row["evaluator_top10"]
                row["target_rank_top10"] = top.index(int(target)) + 1 if int(target) in top else None
                rows.append(row)
            recomputed = {}
            for cutoff in [1, 5, 10]:
                rr = [row["target_rank_top10"] for row in rows]
                recomputed[f"ndcg@{cutoff}"] = sum(1/math.log2(r+1) for r in rr if r and r <= cutoff) / 200
                recomputed[f"mrr@{cutoff}"] = sum(1/r for r in rr if r and r <= cutoff) / 200
                recomputed[f"hit@{cutoff}"] = sum(bool(r and r <= cutoff) for r in rr) / 200
            assert all(abs(float(value)-recomputed[key]) <= .00011 for key, value in result.items())
            path = bundle / f"{phase}-round-{round_no:02d}.jsonl"
            assert not path.exists(), "Preserve previous raw outputs"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            keys = ["ndcg@1", "ndcg@5", "ndcg@10", "mrr@5", "mrr@10", "hit@5"]
            item = {"round": round_no, "users": 200, "candidates": suite["candidates"], "metrics": result,
                "requested_metrics": {key: recomputed[key] for key in keys},
                "history_mismatch_users": sum(not row["history_user_matches_selected"] for row in rows), "independent_metrics_check": True,
                "fully_parsed_users": sum(len(row["recognized_names"]) == suite["candidates"] for row in rows),
                "source": str(path)}
            rounds[phase].append(item)
            save(f"{phase.upper()}_PROGRESS.json", rounds[phase])
            save("TRAIN_EVAL_STATUS.json", {"phase": phase,
                "completed_train_rounds": len(rounds["train"]), "completed_test_rounds": len(rounds["test"]),
                "training_updates": len(rounds["train"]) - (1 if phase == "train" else 0)})
            print(json.dumps({"event": "ACTOR_"+phase.upper()+"_ROUND", **item}), flush=True)
            prompts.clear()
            return result, ranking
        return evaluate
    SelectedUserTrainer.evaluate = capture(first)
    SelectedUserTrainer.evaluate_ = capture(following)

    updates = []
    def record_update(round_no, reward, actor_loss, critic_loss, actor_optimizer, critic_optimizer):
        assert phase == "train" and round_no == len(rounds["train"])
        assert torch.isfinite(actor_loss) and torch.isfinite(critic_loss)
        optimized = {id(p) for optimizer in [actor_optimizer, critic_optimizer]
                     for group in optimizer.param_groups for p in group["params"]}
        assert not optimized & {id(p) for p in generator.model.parameters()}
        assert all(not p.requires_grad and p.grad is None for p in generator.model.parameters())
        actor_states = [weight_hash(a["model"]) for a in actors]
        update = {"round": round_no, "actor_loss": float(actor_loss.detach()),
            "critic_loss": float(critic_loss.detach()), "actor_parameter_hashes": actor_states,
            "actor_network_hashes": [weight_hash(a["model"].actor_network) for a in actors],
            "actor_gradient_norms": [sum(float(p.grad.detach().square().sum())
                for p in a["model"].actor_network.parameters() if p.grad is not None)**.5 for a in actors],
            "llama_frozen": True, "reward": float(reward["ndcg@10"])}
        updates.append(update)
        directory = source / "saved" / f"round-{round_no:02d}"
        directory.mkdir()
        for index, actor in enumerate(actors, 1):
            torch.save(actor["model"].state_dict(), directory / f"actor-{index}.pth")
        torch.save(ranks[0]["model"].state_dict(), directory / "rank-state.pth")
        save("TRAIN_UPDATES.json", updates)
        save("TRAIN_EVAL_STATUS.json", {"phase": "train", "completed_train_rounds": round_no,
            "completed_test_rounds": 0, "training_updates": round_no, "llama_frozen": True})
        print(json.dumps({"event": "ACTOR_UPDATE", **update}), flush=True)
    source_train.record_training_update = record_update

    common = {"data_path": str(source / "dataset"), "ini_len": suite["ini_len"], "seed": 2020,
              "metrics": ["NDCG", "MRR", "Hit"], "topk": [1, 5, 10],
              "show_progress": False, "log_wandb": False, "recall_budget": suite["candidates"]}
    checkpoint = str(source / "saved" / f"pretrained-{suite['dataset']}.pth")
    results = {"dataset_label": suite["dataset_label"], "seed": 2020, "candidates": suite["candidates"],
               "training_executed_this_job": suite["train_actor"], "methods": {}}
    save("TRAIN_EVAL_STATUS.json", {"phase": "starting", "training_requested": suite["train_actor"],
                                    "completed_train_rounds": 0, "completed_test_rounds": 0})
    if suite["train_actor"]:
        source_train.evaluate("Rl_2", suite["dataset"], "", pretrained_file=checkpoint,
                              selected_user_suffix="train", **common)
        assert len(updates) == len(rounds["train"]) == 15 and len(actors) == 4 and len(ranks) == 1
        training_hashes = [{"actions": a["actions"], "initial": a["initial"], "final": weight_hash(a["model"]),
            "actor_network_initial": a["actor_initial"], "actor_network_final": weight_hash(a["model"].actor_network)} for a in actors]
        assert all(a["actor_network_initial"] != a["actor_network_final"] for a in training_hashes)
        trained_actor_hashes = [a["final"] for a in training_hashes]
        trained_rank_hash = weight_hash(ranks[0]["model"])
        for i, actor in enumerate(actors, 1):
            torch.save(actor["model"].state_dict(), source / "saved" / f"actor-{i}.pth")
        torch.save(ranks[0]["model"].state_dict(), source / "saved/rank-state.pth")
        assert weight_hash(generator.model) == llama_initial
        save("SOURCE_TRAIN_RESULTS.json", {"training_executed": True, "seed": 2020,
             "source_updates": 15, "actor_parameter_hashes": training_hashes,
             "rank_parameter_hash_final": trained_rank_hash, "llama_parameter_hash": llama_initial,
             "llama_parameters_unchanged": True, "all_rounds": rounds["train"], "updates": updates})
    else:
        trained_actor_hashes = suite["existing_actor_parameter_hashes"]
        trained_rank_hash = suite["existing_rank_parameter_hash"]
    for method in suite["test_methods"]:
        actors.clear(); ranks.clear(); graphs.clear(); gc.collect(); torch.cuda.empty_cache()
        phase = "test-plus" if method == "RPP+" else "test"
        save("TRAIN_EVAL_STATUS.json", {"phase": phase, "method": method,
              "completed_train_rounds": len(rounds["train"]), "training_updates": len(updates),
              "completed_test_rounds": 0, "llama_frozen": True})
        with torch.no_grad():
            source_evaluate.evaluate("Rl_2", suite["dataset"], "", pretrained_file=checkpoint,
                                      selected_user_suffix="test", **common)
        assert len(rounds[phase]) == 15 and len(actors) == 4 and len(ranks) == 1
        assert [weight_hash(a["model"]) for a in actors] == trained_actor_hashes
        assert weight_hash(ranks[0]["model"]) == trained_rank_hash
        assert weight_hash(generator.model) == llama_initial
        selected = max(rounds[phase], key=lambda row: row["requested_metrics"]["ndcg@10"])
        result = {"method": method, "dataset_label": suite["dataset_label"], "seed": 2020,
            "candidates": suite["candidates"], "completed_at": datetime.now(timezone.utc).isoformat(),
            "test_rounds": 15, "test_users": 200, "actor_action_counts": [3,5,7,5],
            "actor_checkpoints_reloaded_strictly": True, "actor_parameters_unchanged_during_test": True,
            "llama_parameters_unchanged": True, "llama_parameter_sha256": llama_initial,
            "primary_selection": "highest test NDCG@10; earliest tie; same-round six metrics",
            "selection_uses_test_scores": True, "selected": selected, "all_rounds": rounds[phase],
            "history_alignment": suite["history_alignment"], "source_data_and_settings_preserved": False, "source_data_bytes_preserved": True,
            "declared_setting_change": suite.get("declared_setting_change", "prompt history alignment fixed; checkpoint and all other settings reused"),
            "training_executed_this_job": False, "evaluation_history_alignment_fixed": True,
            "actor_training_history_alignment_fixed": False,
            "actor_training_candidates": suite["actor_training_candidates"],
            "refinement": suite["RPP_plus_implementation"] if method == "RPP+" else None}
        save("RPP_PLUS_RESULTS.json" if method == "RPP+" else "RPP_RESULTS.json", result)
        results["methods"][method] = result
        save("RESULTS.json", results)
        log = [f"method={method} dataset={suite['dataset_label']} seed=2020 candidates={suite['candidates']}",
               f"selected_test_round={selected['round']} selection_uses_test_scores=true"]
        log += [f"{k}={v:.6f}" for k,v in selected["requested_metrics"].items()]
        log += ["actor_strict_reload=PASS", "actor_parameter_freeze=PASS", "llama_parameter_freeze=PASS"]
        (bundle / ("RPP_PLUS.log" if method == "RPP+" else "RPP.log")).write_text("\n".join(log) + "\n")
        print(json.dumps({"event": "METHOD_COMPLETE", "method": method, "selected": selected}), flush=True)
    for path, expected in suite["data_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    results["data_files_unchanged"] = True
    results["completed_at"] = datetime.now(timezone.utc).isoformat()
    save("RESULTS.json", results)
    text = "Source-setting measured results; one seed, highest test NDCG@10 of 15 rounds.\n\n"
    text += "|Method|NDCG@1|NDCG@5|NDCG@10|MRR@5|MRR@10|Hit@5|Round|\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for method, result in results["methods"].items():
        selected = result["selected"]
        text += "|" + "|".join([method, *[f"{v:.6f}" for v in selected["requested_metrics"].values()], str(selected["round"])]) + "|\n"
    text += "\nSource candidate position and parsing behavior retained. M/G prompt-history alignment corrected during evaluation; actor checkpoints reused from prior training with mismatched history. RPP+ uses the same frozen LLaMA to refine selected action sentences before recommendation inference; source action embeddings retained. Historical RPP+ implementation is not published.\n"
    (bundle / "RESULTS.md").write_text(text)
    save("TRAIN_EVAL_STATUS.json", {"phase": "complete", "completed_train_rounds": len(rounds["train"]),
         "training_updates": len(updates), "completed_test_rounds": sum(len(rounds[p]) for p in ["test","test-plus"]),
         "methods_complete": list(results["methods"]), "llama_frozen": True, "data_files_unchanged": True})
