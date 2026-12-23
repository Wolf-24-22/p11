# Subword Fertility Alignment and Pivot-Guided Adapter Merging for Low-Resource Indic LLMs

Final-year research project investigating:
- **D1**: Fertility-balanced allocation of new BPE merge budget across Hindi (`hi`), Telugu (`te`), and Tamil (`ta`), evaluated for parity relative to English (`en`) on parallel text.
- **D2**: Layer-wise English-pivot representation-similarity-guided adapter merging vs uniform weights (with shuffled-pivot control).
- **D3**: A `2 x 7` factorial analysis (`{original, extended}` tokenizer x `{zero_shot_en, indic_only, stacking, averaging, task_arithmetic, ties_dare, pivot_guided}`) with English retention and efficiency accounting under small free-T4 compute budgets.

*(Full setup, reproduction, and handoff instructions updated in Phase 6.)*
