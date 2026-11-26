# Held-out replication tests (fixed 2026-11-26, before the cross-participant summary)

P01 is the **discovery participant**. The three hypotheses below were all suggested by looking at P01's data after Phase 2, so P01 can't count as evidence for any of them. The **primary** tests use the 9 held-out participants: P04, P05, P06, P07, P09, P11, P12, P13 and P14. The same tests with P01 included (N = 10) are reported as secondary and labelled as such. Code: `cross_tests` in [explore_summary.py](../explore_summary.py).

**Seen before fixing:** only P04's per-participant log (its pooled, tempo-group and latency numbers). No other held-out participant had finished, and no cross-participant statistic had been computed.

Per participant, decoding z = (observed − null mean) / null SD. It's averaged over the offset and Fourier nulls and both split directions, each fit against its own 1,000 + 1,000 null draws (`explore_tempo.py`).

| | Hypothesis (from P01) | Statistic per participant | Test, one-sided, α = 0.05 |
|---|---|---|---|
| H1 | Fitting per tempo group decodes better than pooling | z(tempo) − z(pooled) | Wilcoxon signed-rank > 0; sign test reported too |
| H2 | The 158–167 bpm group (S04, S14, S22) carries it | z(158–167) − mean z(other three groups) | Wilcoxon signed-rank > 0; sign test reported too |
| H3 | Response phase shifts with tempo (a fixed-latency response; P01 τ ≈ 326 ms) | latency p_tempo ≤ 0.05 | binomial count against a 5% false-positive rate; τ reported descriptively |

**Area / ring (descriptive):** the number of participants whose area sign-flip test passes in both halves, for the pooled and tempo-group fits, and Spearman ρ between the SNR proxy (held-out radius / Fourier floor) and the better half's area p. A ring would show up as area passing, more often in higher-SNR participants.

**Amendment to H3 (same day, after P04, P06 and P07 had run, before any cross-participant statistic).** The p_tempo permutation as first written shuffled beat rate across all 12 stimuli. The lyrics and no-lyrics versions of a song (S01/S11, S02/S12, S03/S13, S04/S14) share both tempo and any song-specific response phase. Splitting them under the shuffle credits that song phase to tempo, so the test is anti-conservative. P04 exposed it: its τ sat at the edge of the grid (−300 ms) with a full-width CI, yet p_tempo was 0.004.

H3 now uses p_tempo from a **song-level** shuffle: 8 songs, each version of a song sharing the song's mean f0. The old value is kept as `p_tempo_stimulus_shuffle`. The fix was prompted by a held-out result, but it removes a bias toward passing rather than adding one, and it's applied to every participant including P01.

Three tests at α = 0.05 with no correction. A Holm correction across H1–H3 is reported alongside.
