import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = REPO_ROOT / "agentic_graphrag"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import graphrag_retrieval as gr  # noqa: E402


class EvidencePackTests(unittest.TestCase):
    def test_dedup_rerank_budgeting(self) -> None:
        records = [
            {"chunk_text": "Project Atlas had a Redis cache incident during the March outage.", "score": 0.92},
            {"chunk_text": "Project Atlas had a Redis cache incident during the March outage.", "score": 0.91},
            {"chunk_text": "Backend team executed migration rollback and hotfix.", "score": 0.88},
            {"chunk_text": "Data Engineering handles ETL and Snowflake pipelines.", "score": 0.66},
        ]
        pack = gr.build_evidence_pack_from_context_records(
            "What caused the Atlas outage and what did backend do?",
            records,
            budget=2,
        )
        self.assertLessEqual(pack["selected_count"], 2)
        self.assertGreater(pack["dedup_ratio"], 0.0)
        contexts = gr.evidence_pack_to_contexts(pack)
        self.assertTrue(any("Atlas" in c for c in contexts))

    def test_claim_filter_removes_unsupported_sentences(self) -> None:
        evidence = [
            "Arjun Reddy executed the migration rollback for Atlas.",
            "Deepak Menon found the Redis cache issue in Mumbai.",
        ]
        answer = (
            "Arjun Reddy executed the migration rollback. "
            "Deepak Menon found the Redis issue. "
            "The outage was caused by a Kubernetes upgrade."
        )
        filtered = gr.filter_answer_by_evidence(answer, evidence, min_overlap_ratio=0.2)
        self.assertIn("Arjun Reddy", filtered["answer"])
        self.assertNotIn("Kubernetes upgrade", filtered["answer"])
        self.assertGreaterEqual(filtered["dropped_count"], 1)

    def test_tool_event_pack_serialization_for_eval_contexts(self) -> None:
        tool_events = [
            {
                "name": "search_handbook_chunks",
                "tool_call_id": "t1",
                "args": {"seed_entity_id": "Project Atlas"},
                "content": "Atlas outage happened on March 15."
                + gr.CHUNK_CONTEXT_SEP
                + "Redis cache in Mumbai was flushed by Platform.",
            },
            {
                "name": "read_neo4j_cypher",
                "tool_call_id": "t2",
                "args": {},
                "content": '[{"person":"Rahul Sharma","role":"Engineering Manager, Backend"}]',
            },
        ]
        pack = gr.build_evidence_pack_from_tool_events(
            "Who handled Atlas outage and what was the chain?",
            tool_events,
            budget=3,
        )
        contexts = gr.evidence_pack_to_contexts(pack)
        self.assertEqual(pack["selected_count"], len(contexts))
        self.assertTrue(any("Rahul Sharma" in c for c in contexts))
        self.assertLessEqual(len(contexts), 3)

    def test_tool_event_json_rows_keep_scores(self) -> None:
        tool_events = [
            {
                "name": "search_handbook_chunks",
                "tool_call_id": "t1",
                "args": {"seed_entity_id": "Project Atlas"},
                "content": (
                    '[{"chunk_id":"c1","score":0.91,"relevance_score":0.82,'
                    '"text":"Atlas outage root cause was migration + Redis."},'
                    '{"chunk_id":"c2","score":0.65,"relevance_score":0.21,'
                    '"text":"Unrelated release process notes."}]'
                ),
            }
        ]
        pack = gr.build_evidence_pack_from_tool_events(
            "What caused Atlas outage?",
            tool_events,
            budget=1,
        )
        self.assertEqual(pack["selected_count"], 1)
        item = pack["items"][0]
        self.assertEqual(item.get("chunk_id"), "c1")
        self.assertGreater(float(item.get("score") or 0.0), 0.8)


if __name__ == "__main__":
    unittest.main()
