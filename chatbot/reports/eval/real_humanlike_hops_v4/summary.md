# SILVER (SOURCE-VALIDATED) EVALUATION — NOT HUMAN GOLD

Model: ollama:qwen3:0.6b

Hop metrics: Micro answer-token Accuracy_Jaccard=TP/(TP+FP+FN), Precision, Recall, and F1 computed separately for single_hop, explicit_multi_hop, and implicit_multi_hop.

| Metric | Value |
|---|---:|
| cases | 30 |
| label_level | silver |
| json_validity | 1.0 |
| route_accuracy | 0.9666666666666667 |
| intent_accuracy | 1.0 |
| entity_extraction_precision | 1.0 |
| entity_extraction_recall | 1.0 |
| entity_extraction_f1 | 1.0 |
| entity_link_top1 | 1.0 |
| entity_link_set_accuracy | 1.0 |
| query_template_accuracy | 0.8 |
| query_execution_success | 1.0 |
| evidence_precision | 1.0 |
| evidence_recall | 1.0 |
| answer_exact_match | 0.5333333333333333 |
| answer_token_f1 | 1.0 |
| answer_factual_set_precision | 0.6666666666666666 |
| answer_factual_set_recall | 0.6666666666666666 |
| answer_factual_set_f1 | 0.6666666666666666 |
| numeric_exactness | not_measured |
| citation_id_precision | 1.0 |
| citation_url_precision | 1.0 |
| source_supported_rate | 1.0 |
| refusal_accuracy | 0.8333333333333334 |
| not_found_accuracy | not_measured |
| clarify_accuracy | not_measured |
| status_accuracy | 0.9666666666666667 |
| multi_hop_cases | 12 |
| multi_hop_success | 1.0 |
| premature_stop_rate | 0.0 |
| truncated_rows | 0 |
| iterations_avg | 0.9333333333333333 |
| iterations_p95 | 2.0 |
| latency_median_ms | 2345.091 |
| latency_p95_ms | 4469.358 |
| timeout_count | 0 |
| error_count | 0 |
| factual_correctness_llm_judge | not_measured |
| hallucination_rate_llm_judge | not_measured |
| hop_single_hop_cases | 8 |
| hop_single_hop_accuracy_jaccard | 1.0 |
| hop_single_hop_precision | 1.0 |
| hop_single_hop_recall | 1.0 |
| hop_single_hop_f1 | 1.0 |
| hop_single_hop_route_accuracy | 1.0 |
| hop_single_hop_intent_accuracy | 1.0 |
| hop_single_hop_status_accuracy | 1.0 |
| hop_explicit_multi_hop_cases | 8 |
| hop_explicit_multi_hop_accuracy_jaccard | 1.0 |
| hop_explicit_multi_hop_precision | 1.0 |
| hop_explicit_multi_hop_recall | 1.0 |
| hop_explicit_multi_hop_f1 | 1.0 |
| hop_explicit_multi_hop_route_accuracy | 1.0 |
| hop_explicit_multi_hop_intent_accuracy | 1.0 |
| hop_explicit_multi_hop_status_accuracy | 1.0 |
| hop_implicit_multi_hop_cases | 8 |
| hop_implicit_multi_hop_accuracy_jaccard | 1.0 |
| hop_implicit_multi_hop_precision | 1.0 |
| hop_implicit_multi_hop_recall | 1.0 |
| hop_implicit_multi_hop_f1 | 1.0 |
| hop_implicit_multi_hop_route_accuracy | 1.0 |
| hop_implicit_multi_hop_intent_accuracy | 1.0 |
| hop_implicit_multi_hop_status_accuracy | 1.0 |
