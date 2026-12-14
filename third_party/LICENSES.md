# Third-Party Notices

The MIT license at the repository root applies only to original PaSS-MIL code.
It does not replace the license of copied, adapted, or optionally loaded
third-party code. The following baseline adapters are retained only to run the
paper benchmark protocol; full third-party repositories are not distributed.

| Component | Upstream source | License status | Local use |
| --- | --- | --- | --- |
| CLAM | `mahmoodlab/CLAM` | GPL-3.0, verified from the supplied `LICENSE.md` | CLAM baseline adapter and feature-format guidance. GPL obligations apply to derivative code. |
| MambaMIL | `isyangshu/MambaMIL` | No repository-root license was present in the supplied source snapshot. Its bundled Mamba source is Apache-2.0. | Optional MambaMIL and SRMambaMIL baseline adapter. Obtain and follow the upstream terms before use or redistribution. |
| 2DMamba | `AtlasAnalyticsLab/2DMamba` | No license file was present in the supplied source snapshot. | Optional 2DMambaMIL baseline adapter. Obtain and follow the upstream terms before use or redistribution. |
| Mamba | `state-spaces/mamba` | Apache-2.0 | Runtime dependency for the PaSS-MIL Mamba backbone. |
| causal-conv1d | `Dao-AILab/causal-conv1d` | Upstream license applies. | Optional compiled runtime dependency. |
| S4 | `HazyResearch/state-spaces` | Apache-2.0 in the supplied source snapshot. | Optional S4MIL baseline adapter. |
| PSA-MIL | `microsoft/PSA-MIL` | Apache-2.0 in the supplied source snapshot. | Optional PSA-MIL baseline adapter. |

The CLAM, MambaMIL, and 2DMamba entries are intentionally explicit because
their license conditions differ or could not be verified from the supplied
source trees. Do not infer that the repository MIT license relicenses these
components.
