# Model card

No selected v2 trained weights or held-out metrics are available. The comparison and lock workflow is prepared for the [private GPU run](phase3-4-execution.md).


| Field | Status |
| --- | --- |
| Name | RetinaLens |
| Intended use | Academic retrospective screening-support research |
| Inputs | Fundus RGB image, optional simulated age and HbA1c in fusion candidates |
| Outputs | Five grade probabilities, quality, confidence, abstention, model attribution |
| Training data | APTOS v2 image-level groups with mixed-grade duplicate components quarantined |
| Local checkpoint | Historical v1 MobileNet smoke artifacts, incompatible with v2 |
| Final candidate | Pending full validation comparison |
| Held-out and external metrics | Pending |
| Approval | No academic approved model is currently served |
| Intended operating condition | Local loopback, no live clinical decisions |

Synthetic variables provide a test of fusion and provenance. Unknown patient identity, source population shifts and limited rare grades constrain inference. The clinical deployment requirements and validation evidence are described in the governance checklist.
