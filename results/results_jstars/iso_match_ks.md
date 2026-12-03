| variant | subset | pooled IoU mean±SD (7 seeds) | Δ vs original [paired p, n+] | event-macro | Δ macro vs original [95% CI over events] | improved vs original |
|---|---|---|---|---|---|---|
| o original per-event q75 | all 10 events | 0.621±0.007 | - | 0.629 | - | - |
| a per-chip q75 (all pixels, ks_preshift style) | all 10 events | 0.501±0.029 | -0.120 [p=0.000, 0/7] | 0.540 | -0.089 [-0.191,-0.015] | 4/10 |
| a2 per-chip q75 over pixels valid in both images (>-30 dB) | all 10 events | 0.532±0.027 | -0.089 [p=0.000, 0/7] | 0.560 | -0.069 [-0.149,-0.012] | 4/10 |
| n no shift | all 10 events | 0.607±0.012 | -0.014 [p=0.001, 0/7] | 0.528 | -0.101 [-0.238,+0.002] | 4/10 |
| o original per-event q75 | excl. 562 & 1111002 | 0.620±0.008 | - | 0.631 | - | - |
| a per-chip q75 (all pixels, ks_preshift style) | excl. 562 & 1111002 | 0.508±0.031 | -0.112 [p=0.000, 0/7] | 0.576 | -0.055 [-0.103,-0.014] | 3/8 |
| a2 per-chip q75 over pixels valid in both images (>-30 dB) | excl. 562 & 1111002 | 0.537±0.028 | -0.083 [p=0.000, 0/7] | 0.589 | -0.042 [-0.076,-0.012] | 3/8 |
| n no shift | excl. 562 & 1111002 | 0.621±0.012 | +0.001 [p=0.662, 4/7] | 0.628 | -0.004 [-0.022,+0.010] | 4/8 |

| event | original | per-chip a | per-chip a2 | no shift |
|---|---|---|---|---|
| 562 | 0.677 | 0.198 | 0.300 | 0.061 |
| 1111002 | 0.563 | 0.596 | 0.593 | 0.200 |