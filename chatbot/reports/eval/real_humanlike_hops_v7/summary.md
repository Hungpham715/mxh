# SILVER (SOURCE-VALIDATED) EVALUATION — NOT HUMAN GOLD

Model: ollama:qwen3:0.6b

Hop metrics: Micro answer-value Accuracy_Jaccard=TP/(TP+FP+FN), Precision, Recall, and F1 computed separately for single_hop, explicit_multi_hop, and implicit_multi_hop. Answer-content metrics (answer_exact_match, answer_token_f1, answer_factual_set_*, hop_*) score the server-extracted canonical answer values embedded verbatim in the natural-language answer; answer_surface_token_f1 scores the full prose against the canonical values and is lower by design because of the conversational wrapper.

| Metric | Value |
|---|---:|
| cases | 306 |
| label_level | silver |
| json_validity | 0.9836601307189542 |
| route_accuracy | 1.0 |
| intent_accuracy | 1.0 |
| entity_extraction_precision | 1.0 |
| entity_extraction_recall | 1.0 |
| entity_extraction_f1 | 1.0 |
| entity_link_top1 | 1.0 |
| entity_link_set_accuracy | 1.0 |
| query_template_accuracy | 0.9803921568627451 |
| query_execution_success | 1.0 |
| evidence_precision | 1.0 |
| evidence_recall | 1.0 |
| answer_exact_match | 0.9803921568627451 |
| answer_token_f1 | 1.0 |
| answer_surface_token_f1 | 0.4965007056956074 |
| answer_factual_set_precision | 1.0 |
| answer_factual_set_recall | 1.0 |
| answer_factual_set_f1 | 1.0 |
| numeric_exactness | 1.0 |
| citation_id_precision | 1.0 |
| citation_url_precision | 1.0 |
| source_supported_rate | 1.0 |
| refusal_accuracy | 1.0 |
| not_found_accuracy | not_measured |
| clarify_accuracy | not_measured |
| status_accuracy | 1.0 |
| multi_hop_cases | 150 |
| multi_hop_success | 1.0 |
| premature_stop_rate | 0.0 |
| truncated_rows | 1 |
| iterations_avg | 1.1437908496732025 |
| iterations_p95 | 2.0 |
| latency_median_ms | 12245.013500000001 |
| latency_p95_ms | 35653.031 |
| timeout_count | 0 |
| error_count | 0 |
| factual_correctness_llm_judge | not_measured |
| hallucination_rate_llm_judge | not_measured |
| hop_single_hop_cases | 100 |
| hop_single_hop_accuracy_jaccard | 1.0 |
| hop_single_hop_precision | 1.0 |
| hop_single_hop_recall | 1.0 |
| hop_single_hop_f1 | 1.0 |
| hop_single_hop_route_accuracy | 1.0 |
| hop_single_hop_intent_accuracy | 1.0 |
| hop_single_hop_status_accuracy | 1.0 |
| hop_explicit_multi_hop_cases | 100 |
| hop_explicit_multi_hop_accuracy_jaccard | 1.0 |
| hop_explicit_multi_hop_precision | 1.0 |
| hop_explicit_multi_hop_recall | 1.0 |
| hop_explicit_multi_hop_f1 | 1.0 |
| hop_explicit_multi_hop_route_accuracy | 1.0 |
| hop_explicit_multi_hop_intent_accuracy | 1.0 |
| hop_explicit_multi_hop_status_accuracy | 1.0 |
| hop_implicit_multi_hop_cases | 100 |
| hop_implicit_multi_hop_accuracy_jaccard | 1.0 |
| hop_implicit_multi_hop_precision | 1.0 |
| hop_implicit_multi_hop_recall | 1.0 |
| hop_implicit_multi_hop_f1 | 1.0 |
| hop_implicit_multi_hop_route_accuracy | 1.0 |
| hop_implicit_multi_hop_intent_accuracy | 1.0 |
| hop_implicit_multi_hop_status_accuracy | 1.0 |
