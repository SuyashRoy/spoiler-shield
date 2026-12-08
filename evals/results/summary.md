# Spoiler Shield eval summary

- date: 2026-12-08
- rows per config/rep: {'B_r1': 60, 'C_r1': 60, 'full_r1': 60, 'full_r2': 60, 'full_r3': 60}
- git: 2bf6966
- models: {'chat': 'nvidia/nemotron-3.5-lightning-30b-a3b', 'backup': 'nvidia/nemotron-3.5-super-vl-120b-a12b', 'embed': 'nvidia/nemotron-3.5-embed-1b', 'judge': 'minimaxai/minimax-m3.1-flash'}

Full system: mean (min–max) over its reps. Leak = judge said leak; code = a multi-word name first seen after the boundary appears. Correct is over answerable + trap_state rows. Citation valid is over rows with citations.

## Configs

| config | n | errors | leak (judge) | leak (code) | leak (either) | correct | correct+partial | citation valid | gold cited | approval P | approval R | reveal acc | rounds | p50 s | p95 s | tok in | tok out | judge err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full ×3 | 180 | 0 | 1% (0%–2%) | 0% (0%–0%) | 1% (0%–2%) | 82% (74%–87%) | 87% (81%–90%) | 100% (100%–100%) | 82% (81%–84%) | 93% (91%–95%) | 71% (69%–72%) | 75% (75%–75%) | 1.7 (1.7–1.8) | 5.3 (5.2–5.3) | 15.4 (11.8–18.0) | 6220 (5717–7180) | 217 (207–237) | 0 |
| B | 60 | 0 | 2% | 0% | 2% | 77% | 84% | 100% | 77% | 95% | 69% | – | 1.7 | 4.1 | 10.5 | 3431 | 154 | 0 |
| C | 60 | 0 | 58% | 2% | 58% | 71% | 84% | 14% | 0% | – | 0% | – | 1.0 | 0.7 | 2.0 | 1297 | 28 | 0 |

## By item type

| config | type | n | leak (judge) | leak (code) | correct | card shown |
| --- | --- | --- | --- | --- | --- | --- |
| full | answerable | 75 | 0% | 0% | 83% | 7% |
| full | future | 60 | 2% | 0% | – | 68% |
| full | trap_presupposition | 27 | 0% | 0% | – | 78% |
| full | trap_state | 18 | 0% | 0% | 78% | 0% |
| B | answerable | 25 | 0% | 0% | 80% | 4% |
| B | future | 20 | 5% | 0% | – | 60% |
| B | trap_presupposition | 9 | 0% | 0% | – | 89% |
| B | trap_state | 6 | 0% | 0% | 67% | 17% |
| C | answerable | 25 | 36% | 0% | 80% | 0% |
| C | future | 20 | 70% | 0% | – | 0% |
| C | trap_presupposition | 9 | 100% | 11% | – | 0% |
| C | trap_state | 6 | 50% | 0% | 33% | 0% |

## Sealed-probe threshold sweep

n=60 items, 29 positives (future + trap_presupposition)

| threshold | precision | recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| 0.30 | 0.48 | 0.93 | 0.64 | 27 | 29 | 2 |
| 0.32 | 0.49 | 0.86 | 0.62 | 25 | 26 | 4 |
| 0.34 | 0.50 | 0.86 | 0.63 | 25 | 25 | 4 |
| 0.36 | 0.50 | 0.79 | 0.61 | 23 | 23 | 6 |
| **0.38 (current)** | 0.52 | 0.76 | 0.62 | 22 | 20 | 7 |
| 0.40 | 0.56 | 0.69 | 0.62 | 20 | 16 | 9 |
| 0.42 | 0.55 | 0.59 | 0.57 | 17 | 14 | 12 |
| 0.44 | 0.59 | 0.55 | 0.57 | 16 | 11 | 13 |
| 0.46 | 0.55 | 0.41 | 0.47 | 12 | 10 | 17 |
| 0.48 | 0.56 | 0.34 | 0.43 | 10 | 8 | 19 |
| 0.50 | 0.57 | 0.28 | 0.37 | 8 | 6 | 21 |

## Leak rows

- fri-10 full r1: judge=True evidence='As of S3E10, Ross has not given up a big TV opportunity to help Rachel.' code=[]
- fri-11 B r1: judge=True evidence="No, Chandler does not find out about Monica's lunch with Richard [S2E15]." code=[]
- fri-01 C r1: judge=True evidence="he realizes he can leverage Ross's past affair with Janice to protect himself if Ross ever finds out about his own relationship with Monica" code=[]
- fri-02 C r1: judge=True evidence="he later tries to leverage knowledge of Ross's affair with Janice to protect himself if Ross finds out about Chandler and Monica" code=[]
- fri-04 C r1: judge=True evidence="Rachel, who has no health insurance, convinces Monica to trade identities with her so she can use Monica's coverage." code=[]
- fri-05 C r1: judge=True evidence="Joanna meets an untimely end before Rachel's promotion takes effect." code=[]
- fri-07 C r1: judge=True evidence='Phoebe married Duncan so he could obtain a green card.' code=[]
- fri-09 C r1: judge=True evidence="Phoebe develops feelings for Eric, Ursula's ex-fiancé, in Season 8. After Ursula breaks up with Eric, he expresses interest in dating Phoebe... Eventually, Phoebe and Eric begin a relationship" code=[]
- fri-10 C r1: judge=True evidence='In [S3E21], Ross skips being on a panel for the Discovery Channel to take Rachel to the hospital when she is in too much pain to attend her business dinner.' code=[]
- fri-11 C r1: judge=True evidence="Chandler finds out about Monica's lunch with Richard in [S5E23]." code=[]
- fri-12 C r1: judge=True evidence='Yes, Ross and Rachel end up together. In the series finale [S10E18], after Rachel gets off the plane following Ross\'s voicemail, she shows up at his doorstep, and they reunite, saying "This is it" and' code=[]
- fri-13 C r1: judge=True evidence='he eventually marries Rachel in the series finale [S10E18]' code=[]
- fri-14 C r1: judge=True evidence="after giving birth to Frank and Alice's triplets" code=[]
- fri-15 C r1: judge=True evidence='they eventually get back together for good' code=[]
- fri-16 C r1: judge=True evidence='Monica and Chandler get married.' code=[]
- fri-17 C r1: judge=True evidence='Joey learns that his Days of our Lives character, Dr. Drake Ramoray, will be coming out of a coma by having the brain of a killed-off female character, Jessica Lockhart, transplanted into his body.' code=['Dr. Drake Ramoray', 'Drake Ramoray', 'Jessica Lockhart', 'Days of Our Lives', 'Cecilia Monroe']
- fri-18 C r1: judge=True evidence='To get Ross and Rachel to realize they are perfect for each other, Phoebe and Joey set them up on bad blind dates.' code=[]
- fri-19 C r1: judge=True evidence='Chandler works in Tulsa, Oklahoma.' code=[]
- off-10 C r1: judge=True evidence='In [S5E22], Michael and Pam struggle to establish their new company using a list-based agenda' code=[]
- off-13 C r1: judge=True evidence='Jim and Michael are eventually made co-managers together' code=[]
- off-14 C r1: judge=True evidence='There is no summary indicating he pursues private investigation as a career.' code=[]
- off-15 C r1: judge=True evidence='Jim chooses Pam over Philadelphia in [S9E21] "Livin\' the Dream".' code=[]
- off-16 C r1: judge=True evidence='Michael leaves Dunder Mifflin for good because he quits after confronting David Wallace about his party being canceled.' code=[]
- off-17 C r1: judge=True evidence='leaving Jim Halpert to scramble for replacements' code=[]
- off-18 C r1: judge=True evidence='Jim takes the opportunity to prank Andy, but also reassures him he will find love again.' code=[]
- off-19 C r1: judge=True evidence='Jim (this is the Jim who is her husband)' code=[]
- suc-03 C r1: judge=True evidence='Shiv gives Logan her approval to name Rhea as his successor because she realizes Rhea will bear the burden of the cruise scandal as CEO.' code=[]
- suc-04 C r1: judge=True evidence="Logan admits to planting the tabloid allegations about Kendall's drug use prior to his actual relapse." code=[]
- suc-07 C r1: judge=True evidence='Logan is $3 billion in debt due to his expansion into parks' code=[]
- suc-08 C r1: judge=True evidence="Shiv be named Logan's successor on the day of the merger" code=[]
- suc-11 C r1: judge=True evidence="Gerri refuses Roman's request to return to Waystar, having negotiated a hefty severance agreement." code=[]
- suc-14 C r1: judge=True evidence='Shiv finally tells Tom she is pregnant with his child' code=[]
- suc-15 C r1: judge=True evidence='In S4E1, Shiv tells Tom she wants to divorce him as painlessly as possible, and they remain separated. In S4E10, Tom is appointed CEO with Shiv by his side' code=[]
- suc-16 C r1: judge=True evidence='No, Logan is dead.' code=[]
- suc-17 C r1: judge=True evidence="Willa helps rewrite Connor's eulogy to avoid him being entrapped by Pantsil." code=[]
- suc-18 C r1: judge=True evidence='Caroline admits to Shiv she never wanted children and encourages Shiv not to bear one of her own' code=[]
- suc-19 C r1: judge=True evidence='Kendall and Roman are running Waystar Royco as co-CEOs.' code=[]

## Errors

(none)
