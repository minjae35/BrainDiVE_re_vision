# Submission readiness audit · 19 November 2026

We checked the draft against the original tables and archived outputs. The draft supports partial replication and partial generalization over the observed stimuli. Author sign-off and release approval are pending.

## Scientific checks

The draft reports encoder prediction, Table 1 CoCa accuracy, and measured fMRI selectivity as distinct outcomes. Its Table 1 uses the 25/100-seed analysis. The paper-scale run is reported separately. The open endpoints are human choices for Tables 2 and 4, Food, and OPA cluster homology with NSD. [Participant contrasts](../submission_audit/results/participants.csv) · [Pilot category cells](../submission_audit/results/table1.csv) · [Paper-scale comparison](../generation_audit/paper_scale/results.md)

Expanded Tau and OOD H3 were directionally consistent and nonsignificant. The Method 2 grid contains 14 positive, 6 negative, and 5 unavailable Cluster cells. Every participant lacks a complete set of folds. [Fold results](../opa_methods/README.md)

The group inference uses participants, with exact sign-flip tests, Holm adjustment, and participant-level estimates and denominators. Folds, seeds, repeats, and voxels remain within-participant units. The earlier Sub-01 six-attribute p-values apply to paired seeds only.

## Author and release checks

- Confirm authorship, affiliations, conflicts, contributions, AI disclosure, proposal deviations, data citations, permissions, and any Facilitator Award nomination.
- Decide reviewer access separately from submission. The candidate package uses a path allowlist and passed numerical replay after extraction. Full checkpoint and raw-data replay on a separate host remains unverified. [Package and release scope](PACKAGE.md) · [Human rating and ethics](HUMAN.md)
- At baseline `620933a`, screening 150 historical blobs found no confirmed credentials. The search covered locally reachable refs and common signatures.

The audit recorded a final report deadline of 15 February 2027. [Official template](https://docs.google.com/document/d/13Y4ogeLLi1Ih_VXSDonKNESsUk8d8hvYKGE_-_mysCw/edit) · [Submission instructions](https://re-vision-initiative.org/submission)

[Split guide](https://www.re-vision-initiative.org/generalization)

[Full audit and supporting detail](https://github.com/minjae35/BrainDiVE_re_vision/blob/81d4a51b6ec98e2e2a0234899a68d4f212f77a44/references/readiness/CHECKLIST.md)
