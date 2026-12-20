# T. rex Hold after MST-1

**Current recipe (D-D84).** T. rex Hold uses Arm M. Recover keeps its
140-step settling rule and width bonus. Leave the critic clock off for new
runs on every species and stage. The [certification plan](../NEXT_STEPS.md#3-recommended-training-sessions)
uses fresh seeds 44 and 43. The review below records the evidence and
recommendations before the recipe changed.

**Recommendation for review, 19 December 2026.** Advance Arm M to a fresh
11M-step Hold replication. Keep reset noise 0.05 and the critic clock off.
Score stance from the first step, set the width reward weight to zero and
keep the current landing and six-heading tests. Keep the three handoff
candidates. This review leaves the training defaults and certification pause
in place.

## Why the clock helped before

The old reward changed between steps 200 and 201. A dinosaur holding the
same pose could suddenly gain or lose points for its lean, foot stagger,
foot pressure and width. The width target was also captured at settling.
The critic predicts how much reward remains. Without timing information,
two very similar poses could call for different predictions.

The [critic clock](../../environments/shared/critic_phase.py) told the
critic when that change was coming. Only the critic saw it. It had no
direct control over the neck, tail or actuator limits. A prediction error
can give the policy misleading feedback about an action. A slow joint
movement might even provide a clue about elapsed time. The runs cannot
establish that the neck served this purpose.

Arm M uses `stance_terms_gate = "state"`. Lean depends on two-foot support,
the pressure penalty depends on foot loading, and stagger is scored from
the start. With `stance_width_weight = 0.0` width earns no points, and
`stance_width_reference = "keyframe"` removes the settled target.
On 40 zero-action resets the mean absolute
[change in reward at that boundary](../NEXT_STEPS.md) fell from 0.323 to
0.0011. The judge still checks the first 200 steps for a safe landing.

In the earlier r10 comparison at `1dfe2327`, 392 of 2,730 measured
evaluation episodes exceeded the command limit with the clock off and
0 of 2,728 did with it on. In two r12 runs with the old reward and the
clock off (`20261214_013956` and `20261209_184243`), all 301 violations
in 8,795 measured episodes were neck pitch. Those observations concern
policy commands. They do not show that the hardware ran out of force.
Every MST-1 arm ran with the clock off. The new results support removing
the timed reward change, while leaving the exact cause of the neck
behavior and the independent benefit of a clock unresolved.

## Which reward to take forward

All nine 4M screens used physics r12, PPO recipe `054ab483` and Hold gate
`6ebb324c`. Each entry below counts reset seeds clean at **all six
headings**, out of 40, in training-seed order **42, 60, 80**. The
selected policies all passed their native gates.

| Arm and revision | Width weight | Training noise | Native clean | Clean at 0.05 |
| --- | ---: | ---: | --- | --- |
| M · `4a33c771` | 0 | 0.05 | 40, 40, 40 | 40, 40, 40 |
| M′ · `c3307465` | 0.1 | 0.01 | 40, 40, 40 | 38, 37, 39 |
| M″ · `74470315` | 0.1 | 0.05 | 40, 40, 40 | 40, 40, 40 |

**Keep normal reset noise.** M′ trained and selected its checkpoints on
easier starts. The offline replay used its frozen checkpoints and matching
normalizers with the 0.05 configuration at `74470315`. They still passed
and reached the horizon. Excess landing force accounted for the misses.
That replay matches the test conditions only.

**Prefer M for holding still.** M and M″ isolate the width incentive.
At 0° and 0.05 noise, M″ reduced the mean absolute error from the 280 mm
target by another 2.2, 1.8 and 4.3 mm relative to M. Median spacing
changes by step 200 increased from 9.0, 7.7 and 9.4 mm to 11.2, 11.4
and 13.8 mm. Choose M″ if precise spacing becomes a requirement. The
additional movement did not improve six-heading success. Both arms
avoided sustained saturation, so removing width alone cannot explain
the result.

## What happened after 4M

Each run continued its own numbered 4M pair for 7M additional steps.
The last periodic evaluation was at 11,000,000. The final policy was saved
at 11,004,160. All three official selected policies passed, with 40/40
resets clean across six headings and 240/240 full-length trials each.

| Seed | Selected policy | Worst settling panel after 4M | Peak drift | Peak landing force | Largest width change |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | Robust best at 7.1M | 39/40 | 3.9 mm | 1.204 BW | 65.0 mm |
| 60 | Final | 40/40 | 10.1 mm | 1.311 BW | 53.4 mm |
| 80 | Final | 37/40 | 3.7 mm | 1.352 BW | 41.5 mm |

The last three columns are maxima over the selected policy's six-heading
trials. BW means body weight. The last periodic panel was clean on 40/40
for each seed. Seed 42's final policy also scored 40/40 in a separate
offline replay. Its official selection remains the 7.1M policy.

### Readings against D-D83

- **P1, actuator habits.** All 14,400 periodic episodes in the nine 4M
  screens and 8,400 additional Arm M episodes were measured. None showed
  post-settle saturation or parking. The worst actuator spent zero
  measured steps at absolute command ≥0.99, raw or filtered. The raw
  limit allows 10%. The largest signed episode mean for tail 3 pitch
  was +0.105 across the screens and +0.088 in the continuations, below
  +0.25. Exploratory training still produced isolated limit hits and one
  fall for seed 60 at 10,105,016. All deterministic panels ran to horizon.
- **P2, critic bias.** Strict flatness remains open. With frozen final
  weights, the change in average prediction error from decisions 150–199
  to 200–249 was +0.059%, +0.009% and +0.013% of local mean return.
  Seed 42's paired 95% interval excluded zero. Bias also varied earlier
  in the episode. These small shifts support leaving the clock off for
  this Hold recipe. They cannot establish that a clock would have no effect.
- **P3, landing.** During the first 4M, M fell below 37/40 in seven,
  two and zero panels respectively, all by 1.9M. Every later panel met
  the bar. After 4M the only misses were peak force above 1.5 BW. Retain
  the 80 mm width-change limit at step 200, at most two touchdowns and
  zero airborne substeps after grace.
- **P4, foot re-seating.** No repeated lifting for width reward was
  evident. The 11M selected policies had at most one settling touchdown
  and zero airborne substeps after grace. M offers no width payoff.
  Foot placement still needs monitoring if that incentive returns.

## Budget, selection and rollout

1. **Keep 11M per baseline.** A final checkpoint winning gives no estimate
   of the improvement available at 12M. Seed 42 tied and the chooser kept
   robust-best. Seed 80's final won its comparison. Seed 60 had only the
   final pair available after resuming. To justify 12M, compare matched
   schedules on the same seeds and independent resets. Look for repeatable
   landing or stability gains, including under perturbations.
2. **Keep robust-best, mean-best and final.** The first two track consistency
   and average reward. Handoff compares the available pairs on the existing
   selection panel. Numbered checkpoints remain recovery points. In a local
   replay of seed 60's saved scores, none of the 70 later panels beat the
   3.4M robust-best or 4M mean-best. [PR #802](https://github.com/kuds/mesozoic-labs/pull/802)
   proposes preserving eligible pairs when resuming in a new directory.
   The historical three-way winner for seed 60 remains unknown.
3. **Keep this change local to Hold.** [Recover](../../configs/tyrannosaurus_rex/anatomical/recover.toml)
   inherits Hold settings and has a distinct 140-step settling target.
   Pin its existing behavior explicitly in any Hold recipe PR. The selected
   policies survived the 0.5 m/s lateral probes but failed at 1.0 m/s.
   Recovery needs its own evidence. Keep the clock available for tasks
   with timed reward changes.
4. **Before certification**, validate a dedicated recipe change on current
   main, remeasure the zero-action baseline, check task and plant digests
   and confirm the intended critic setting. Then use fresh certification
   seeds 44 and 43 on one pinned revision. The screens cannot count toward
   certification. To isolate the clock's effect, explicitly vary only
   the critic phase in matched Arm M runs. The notebook switch alone skips
   stages without timed rewards.

## Evidence and scope

The [screen plan](../BEHAVIOR_RECIPES_PLAN.md) defines P1–P4 in D-D83 (5).
Run IDs are `mst1_m_s{seed}`, `mst1_mprime_s{seed}`,
`mst1_mdoubleprime_s{seed}` and `mst1_m_11m_s{seed}`. Use each run's
`stage_config.json`, `eval_episodes.csv`, `diagnostics.npz`,
`handoff_choice.json`, `gate_verdict.json` and
`hold_heading_panel_selected.csv` with its completed manifest.
Count only steps above 4M in the continuation logs. Selection used
resets 2042–2081 and the independent heading panels used 3042–3081.
Exclude zero-action controls from policy counts.

The critic diagnostic replays stochastic actions on resets 3042–3081 with
frozen statistics. Bias is predicted value minus discounted normalized
return with gamma 0.98 and a time-limit bootstrap. Intervals use 10,000
paired bootstrap samples of resets within each model. The three training
seeds are the independent replications. Repeated episodes describe each
policy's behavior and cannot increase that replication count.
