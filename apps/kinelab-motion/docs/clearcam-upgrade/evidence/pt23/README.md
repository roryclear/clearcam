# PT 23 — Anatomy and movement education panel

## Scope and boundaries

On the studio page, **Anatomy & movement** follows the selected exercise whether the camera is off or in use. It reuses registry names and recommended setup cues, never landmarks, confidence, readiness, times or angle values. Each lesson covers the relevant joints, motion, muscles and tissues, plane, movement strategies to look for, everyday relevance and the limits of a single view. Visible examples are not automatic compensation detection, muscle activation, or diagnosis.

- **Shoulder abduction:** Front-view illustration and link to the existing camera-free abduction lesson.
- **Shoulder flexion:** Side-view illustration for anatomy education only; no link implying an approved flexion measurement demo.
- **Sit-to-stand:** Side-view guidance and link to the existing synthetic chair-rise lesson. No seat-contact, loading or clinical score claims.
- **Single-leg stance:** Front-view categorical teaching with the existing P06 lesson. Foot contact, hidden support, loading and balance quality cannot be established from the illustration; the live timer and sway display remain off.
- **Other modes:** Neutral “No anatomy lesson for this mode” message. Previous facts, images and links are cleared rather than reused.

Both SVGs are original schematic drawings with text alternatives and no participant imagery. No dependency, data capture, flags or live measurement behavior changed. Literature links are background reading, not evidence of app validity.

The deltoid and supraspinatus are discussed as shoulder abductors; the scapula normally moves during arm elevation.[1][2]

Anterior deltoid is relevant to arm flexion.[7]

Chair rise involves hip and knee extension; published chair-rise work discusses quadriceps and gluteus maximus in an everyday transfer.[3][5][6]

Gluteus medius contributes to pelvic control in single-leg stance.[4]

## Verification

Base: `631120efad7b274f452e66c4ddc2ae0e92fff5d6` on `clearcam-pt-upgrade`. Windows, Node v24.23.0, Python 3.15.2, Chrome 158.0.8127.108.

| Command | Observed outcome |
| --- | --- |
| `node --test apps/kinelab-motion/tests/education-panel.test.mjs` | RED exit 1: 8 expected assertion failures on the missing lesson data. GREEN exit 0: 8 passed. |
| `node --test apps/kinelab-motion/tests/dom-contract.test.mjs` | Exit 0: 1 passed. |
| `python apps/kinelab-motion/serve.py 4173` (started and stopped by the [browser smoke](browser-smoke.mjs)) | Actual loopback server, not a usage-only check. Smoke RED exit 1: studio had no education disclosure. GREEN exit 0: 1440px keyboard Tab/visible focus, Enter/Space and arrow-key motion selection; all four lessons, unsupported clearing, decoded shoulder diagrams, keyboard-accessible sources, and no effect on education from a synthetic camera denial. At 375px, emulated touch opened the panel and followed the stance lesson; that page requested no camera. Zero uncaught page errors, only same-origin resource loads in the studio, both listeners closed. |
| `node --test apps/kinelab-motion/tests/*.test.mjs` | Exit 0: 367 passed, 0 failed/skipped/cancelled. The existing injected TimelinePlayer fallback diagnostic is not a test failure. |
| `git diff --cached --check` | Exit 0 before the scoped local commit. |

Reproducible browser command (pass an existing scratch directory; second argument can override the Chrome executable):

```bash
node apps/kinelab-motion/docs/clearcam-upgrade/evidence/pt23/browser-smoke.mjs 'C:/Users/soren/AppData/Local/hermes/cache/scratch'
```

No page overflow at 375px or 768px. At 320px the existing studio was 331px wide with or without the panel; the panel's content fit its 295px inner width. The 320px studio layout belongs to the downstream live-view polish. The checks use desktop Chrome and viewport/touch emulation only. They do not establish physical-device, screen-reader, cross-browser, clinician-review or clinical validation results.

## Sources

[1] https://pubmed.ncbi.nlm.nih.gov/20888284
    > "Normal scapulothoracic motions that occur during arm elevation include upward rotation, posterior tilting, and either internal or external rotation."
[2] https://openstax.org/books/anatomy-and-physiology-2e/pages/11-5-muscles-of-the-pectoral-girdle-and-upper-limbs
    > "is the major abductor of the arm"
    > "the supraspinatus (superior to the spine of the scapula)"
    > "Named for their locations, the supraspinatus (superior to the spine of the scapula) and the infraspinatus (inferior to the spine of the scapula) abduct the arm"
[3] https://pubmed.ncbi.nlm.nih.gov/23916233
    > "Thus hip and knee joints were extended and a relatively high knee moment was delivered to control the ground reaction force in a slightly backward direction."
[4] https://pmc.ncbi.nlm.nih.gov/articles/PMC4563323
    > "main function is stabilization of the pelvic region against gravity when an individual is standing on one leg"
[5] https://pubmed.ncbi.nlm.nih.gov/2217543
    > "Rising to a standing position from a sitting position is one of the most important activities of daily life."
[6] https://pubmed.ncbi.nlm.nih.gov/1622314
    > "The onset of muscle activity occurred in the following order: erector spinae, rectus femoris, and vastus medialis (phase 1); biceps femoris, gluteus maximus, and rectus abdominus (phase 2)."
[7] https://www.ncbi.nlm.nih.gov/sites/books/NBK537056/?report=printable
    > "The anterior deltoid works with the pectoralis major to flex the arm when walking."
