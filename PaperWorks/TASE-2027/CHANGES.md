# CHANGES: T-ASE version of the ScopeAD manuscript

Folder: PaperWorks/TASE-2027 (new). PaperWorks/Neuro-2027 and PaperWorks/cvpr-2026-author-kit-template were not modified.

Base text: the CVPR English version (cvpr-2026-author-kit-template, sec_en). Everything that concerns the current method and its evidence comes from PaperWorks/Neuro-2027 (revision of 2026-11-25/26). The manuscript is clean: no red marking and no TODO/TBD.

Build: run make in this folder. It checks the encoding and runs build_pdf.sh, which builds main.pdf and supplementary.pdf together (the two documents reference each other through xr-hyper). State on 2026-11-26: exit code 0, no undefined references or citations, no overfull boxes.

## Format

- IEEEtran V1.8b, journal mode, two columns. IEEEtran.cls, IEEEtran.bst and IEEEabrv.bib are bundled (CTAN).
- main.pdf: 11 pages. The technical content ends on page 10 (about 9.4 pages). The references take about 0.7 page (pages 10-11, 30 entries). The two biography placeholders take about 0.2 page. Page 11 is about one quarter full, so real biographies and a longer author block still fit within 11 pages.
- supplementary.pdf: 9 pages, one column, IEEE style; numbering S1, S2, ... for sections, tables and the algorithm.
- Abstract: 194 words, no citations or equations. Note to Practitioners: 278 words, directly after the abstract. Index Terms follow the Note.

## Anonymous manuscript revision (2026-12-08)

- The review build has 11 main pages, with references on page 11, and 9 supplementary pages. The abstract and Note to Practitioners were revised for the current IEEE RAS limits of 200 and 100–300 words, respectively.
- The current IEEE RAS author information states that the US$175 regular-paper charge applies to each page beyond 12. It gives no 10-page limit excluding references. Biographies and photographs are requested at acceptance.
- The paper now defines the one-shot pose offset and LNO coordinates, records the shallow clustering coefficient in Table S2, and identifies the backbone-matched baselines and their remaining differences.
- The MVTec AD 2 1- and 4-shot values in the main tables and Table S8 come from separate runs of the same configuration. Table V's mean is computed from the unrounded values. The separate test of setting the calibration divisor to one remains unmeasured in the final method.

## Removed relative to the CVPR version

- Fig. 3 (scale calibration), the qualitative comparison of anomaly maps, and the HSA mechanism figure. They show the old nearest-neighbor pipeline.
- Section 4.4 (HSA diagnosis: in-band AUROC 58.0 to 79.6, recall at 1% FPR 36.2 to 45.5). These numbers are not available for the current method, so the claim that the method separates the ambiguous band is no longer made. The HSA motivation (Fig. 1 and the support-size analysis) stays.
- The test_private table and its text. Not run with the current method; the evaluation on the private test sets is named as future work.
- The cumulative ablation table, the token-capacity and cost paragraph, the hyperparameter-sensitivity paragraph, the linear-rank-weight paragraph, and the calibration-aggregation interaction. All were measured with the old pipeline. The discussion now states that the effect of scale calibration was not isolated and that the sensitivity to the parameters has not been measured.
- All old headline numbers (for example 52.18% and +5.87 pp) and every ScopeAD-NN row, column or comparison.

## Not carried over from Neuro-2027

- The ScopeAD-NN section and every analysis of the old nearest-neighbor pipeline (35-class factorial, rank-weight studies, mechanism appendix, HSA protocol appendix, layer-wise normal distance under shifts).
- Corruption robustness and test_private. Neither was run with the current method; the discussion states that robustness to sensor noise and focus errors has not been evaluated.

## Replaced or added

- Method: weighted prototypes with masses, saturated free energy, pose-aware support views (class gate, query-dependent offset), energy-based LSO/LNO calibration, component step and noise guard, complexity. Text condensed from Neuro-2027 sec/3_method.tex; equations unchanged.
- Results on MVTec AD 2 over the three paper support splits (Table I), acquisition condition (Table II), paired statistics against SuperAD (Table III) and a Friedman sentence.
- MVTec AD and VisA on the fixed split (Table IV, seed 0), with the two caveats (one split; parameters selected on this split).
- Module ablation (Table V), saturation over three support draws (Table VI), 1-shot support sensitivity, recorded times with the mixed-hardware caveat (Table VII), resolution budget of the baselines.
- Related work: positioning for energy scores, coreset compression, and rotated support views (AnomalyDINO, SubspaceAD).
- Note to Practitioners, Index Terms, biography placeholders, discussion paragraph on the evaluation protocol.

## Moved to the supplementary

- Notation table (S1) and Algorithm S1, with the full cost of memory, fitting and inference.
- Hyperparameter table (S2), baselines, support splits, statistical procedures, definitions of the ablation configurations.
- Paired statistics for all three metrics (S3), Friedman ranks (S4), acquisition condition for all support sizes (S5), support size against acquisition condition (S6), baselines with four resolutions (S7), fixed-split results with four metrics (S8), details of the 1-shot support sensitivity.
- Full MVTec AD / VisA metrics (S9), module ablation in pAUROC and I-AUROC (S10, S11), saturation per support size (S12), recorded times including SubspaceAD (S13).
- The supplementary contains no ScopeAD-NN material, no test_private, no corruption results and no HSA-diagnosis numbers.

## Figures

- Fig. 1 (figures/fig_intro_motivation.pdf): kept unchanged. It shows the ambiguity of a single observation with nearest-distance scores, which does not depend on the matching rule of the method.
- Fig. 2 (figures/fig_scopead_overview_v3.pdf): the redrawn overview (prototypes, free energy, gated rotated views). The T-ASE figure was regenerated on 2026-12-08 using the final FP16 method, configuration configs/benchmarks/bp_sfe_full_20261122/ad2_bp_sfe_s16.yaml, the fixed 16-image walnuts support, and test_public/bad/006_shift_2.png. Panels (c) and (d) use the calibrated layer outputs, fused resolution outputs, and final component-filled prediction from this query. The marked native pixel is (x=534, y=1522).

Hun Im is the first author. Pilsung Kang is the second and corresponding author.

The default build produces anonymous review PDFs. Keep this internal file and the biography source out of the review upload.

## Items for the final publication version

- Supply affiliations and the corresponding author email address for main.tex.
- Biographies and photographs (sec/7_biographies.tex); the framed boxes only reserve the space.
- Funding and acknowledgment (no acknowledgment section yet).
- Code-availability statement.
- The first-page note on supplementary material (keep or delete, depending on what is uploaded).

## T-ASE rules recorded during the November port

Checked on the web (T-ASE author information, FAQ, final-manuscript checklist):

- Regular paper: 8-12 pages in the final two-column format, including figures, biographies and photographs; overlength charge of US$175 per page.
- Note to Practitioners: required, 100-300 words, after the abstract.
- Abstract of a regular paper: at most 200 words (FAQ), without numbered equations, citations or footnotes.
- Index Terms are required.

Not verified or inconsistent between sources (the authors should confirm before submission):

- From which page the overlength charge applies: the FAQ and the checklist say beyond 12 pages; one Information-for-Authors text says over the first ten.
- Abstract limit: 200 words (FAQ) against 250 words (task brief). The abstract is below both.
- IEEE keyword taxonomy: the current keywords were not checked against the IEEE Thesaurus.
- Format and size rules for supplementary material; requirements for biographies and photographs; whether the 8-page minimum is enforced.

## Caveats that the text keeps

- The results of ScopeAD are development results: the parameters were selected on the fixed support split (seed 0) of the three datasets, and the test sets were reused during development.
- The seed-0 split of MVTec AD 2 is a favorable draw at 1-2 shots; the other two splits were not used during development, but all three share the test set.
- The module ablation is a single-split result without confidence intervals. The coverage-gap diagnosis is post hoc.
- The recorded times come from mixed hardware with concurrent jobs; peak memory was not recorded.
- MVTec AD / VisA comparisons use one support split.
