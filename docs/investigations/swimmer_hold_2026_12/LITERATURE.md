_Written in a session scratch directory on 2026-12-07/08 and moved here on 2026-12-08. File paths that point to files kept in this folder were rewritten to their repository paths (see README.md, "Where the files came from"). Paths that were not rewritten point into that scratch directory: the files or folders they name were not kept, or were split up (README.md lists what was left out)._

# Cephalopod body density relative to seawater: literature for the *Nanaimoteuthis* hold behaviour

2026-12-07. Question: how much heavier than seawater should a cirrate-like animal be? Is "near neutral" better supported than "a few percent heavier"?

## Answer

1. **No published density, weight in water or still-water sinking rate exists for any cirrate**, as far as these searches reach. That covers *Opisthoteuthis*, *Grimpoteuthis*, *Cirroteuthis*, *Stauroteuthis* and *Cirrothauma*. *Vampyroteuthis* has no number either. The evidence for cirrates is a single capture test with no number, observations of drifting, and body composition.
2. **"Near neutral" is better supported than "a few percent heavier" for a cirrate-like animal.**
   - *Cirroteuthis* and *Grimpoteuthis* were seen in "umbrella-style drifting", and neutral buoyancy was confirmed in one captured individual (Villanueva et al. 1997).
   - Most *Stauroteuthis* "floated passively" (Jacoby et al. 2009).
   - *Cirroteuthis muelleri* was seen "motionless and drifting" 500–2600 m above the seafloor (Golikov et al. 2023).
   - *Stauroteuthis* bodies are 92–95% water.
   - *Vampyroteuthis*, the closest living relative outside Octopoda, is reported as neutrally buoyant (Hoving & Robison 2012).
3. **"A few percent heavier" (2–4%) is the measured range for muscular coleoids that swim all the time to stay up.**
   - Brief squid: about 3.4–4.0%.
   - *Todarodes pacificus*: density contrast 1.029. This is unconfirmed.
   - Cuttlefish tissue without the cuttlebone: about 4% denser than seawater.
   - Clarke et al. 1979 treat a weight in seawater above 2% of weight in air as the mark of a squid that "must swim actively to prevent sinking".
   - Applying this range to a cirrate contradicts the observations of passive drifting.
4. **Defensible range for a cirrate-like animal: weight in water 0 to about 1% of weight in air.** In the sweep this is `delta` 0–0.01, where `gravcomp = 1 - delta` in `hold_sink/sink.py`, so `delta` is exactly this ratio. A central value near 0.005 fits both kinds of evidence:
   - the drifting reports and the one neutral capture test;
   - the hint that a bottom-dwelling *Opisthoteuthis* is slightly heavy: MBARI says it "parachutes back to the seafloor".

   The 1% ceiling is **my own derivation**, not a published value (see "Derived estimate"). With seawater-like body fluid and 92–95% water, I get 0.4–1.1% heavier. Any sulphate or ammonium substitution in the fluid would lower that.
5. **This bears directly on what "hold" should mean.** Near neutral, the animal does not "just fall"; it drifts slowly and makes small corrections. Real cirrates drift with the web spread and scull their fins when disturbed. This matches the "give and take as it floats up and down" in the request. At 2–4% heavier, hold would become continuous effortful hovering, which is the squid case.
6. **Caveat on the species itself.** *Nanaimoteuthis* is known from jaws only (Ikegami et al. 2026, doi:10.1126/science.aea6285, abstract only, as in `righting/RIGHTING.md`), so its tissue composition is unknown. The cirrate placement is the only basis for borrowing cirrate buoyancy. A large, more muscular animal would push the value up toward the incirrate or squid range. That inference is mine; no source addresses it.

Units: Denton & Gilpin-Brown give buoyancy as weight in seawater ÷ weight in air, which equals 1 − ρ_sw/ρ_body. For small values this is close to ρ_body/ρ_sw − 1. A density contrast g = 1.029 is therefore about 2.8% of weight in air.

## How the sources were read

- WebFetch failed for cambridge.org and www.nature.com because neither host resolves in this session's network. The tool said to stop trying other hosts after a second failure, so I did not try any more hosts.
- **Nothing below was READ IN FULL.** Every entry comes from WebSearch result text. WebSearch returns a summary written by a model, with verbatim fragments embedded in it.
- In the "Quoted" lines:
  - **verbatim** means the text appeared as a quoted fragment in the result.
  - **paraphrase** means the search summary's own wording. The original sentence was not seen.
- These open-access full texts exist and could upgrade several entries if the network is widened:
  - plymsea.ac.uk/id/eprint/2137 (Sepia 1961)
  - pmc.ncbi.nlm.nih.gov PMC3479720 (Hoving & Robison 2012)
  - PMC10291714 (Golikov 2023)
  - int-res.com ab/v5/n1/p13-22 (Jacoby 2009, CC BY)
  - research.birmingham.ac.uk (Clements 2017)

## Values found

### Cirrate octopods (Cirrata), the target group

**C1. *Cirroteuthis* sp. and *Grimpoteuthis* sp. (Mid-Atlantic Ridge, 2702–4527 m)**
- **Quantity:** buoyancy of a captured animal; locomotion modes.
- **Value:** neutral (one individual). No number.
- **Method:** video from the submersible *Nautile*; buoyancy checked after capture. The method of the check was not seen.
- **Citation:** Villanueva, Segonzac & Guerra 1997, *Mar. Biol.* 129:113–122, doi:10.1007/s002270050152.
- **Quoted (verbatim):** "Neutral buoyancy was confirmed in one individual"; "four different modes of active locomotion, namely crawling, take-off, fin-swimming, and pumping, and one apparently passive mode of locomotion, umbrella-style drifting".
- **Quoted (paraphrase):** the buoyancy "enables passive drifting in the umbrella-style attitude observed in Cirroteuthis spp., possibly using near-bottom ocean currents".
- **Status:** ABSTRACT ONLY. `RIGHTING.md` row 10 attaches this sentence to the 2000 *O. grimaldii* paper. It belongs to this 1997 paper.

**C2. *Stauroteuthis syrtensis* (NW Atlantic canyons, below 600 m, within 100 m of the bottom)**
- **Quantity:** whole-body water content; behaviour.
- **Value:** 92–95% water; carbon 9–22%; nitrogen 2–4%. That C and N are percentages of dry mass is my assumption. Most animals floated passively.
- **Method:** 9 animals analysed; submersible observations.
- **Citation:** Jacoby, Youngbluth, Frost, Flood, Uiblein, Båmstedt, Pagès & Shale 2009, *Aquat. Biol.* 5:13–22, doi:10.3354/ab00117, https://int-res.com/abstracts/ab/v5/n1/p13-22.
- **Quoted (verbatim):** "The bodies of 9 octopods comprised 92 to 95% water, with tissue containing 9 to 22% carbon (C) and 2 to 4% nitrogen (N)."
- **Quoted (paraphrase):** "Most floated passively with their arms gathered, and when disturbed they swam slowly by sculling their fins." The authors call the species "relatively torpid" and "a benthopelagic, relatively passive copepod predator".
- **Status:** ABSTRACT ONLY. No density, and the abstract does not use the word "buoyant".

**C3. *Cirroteuthis muelleri* (Arctic)**
- **Quantity:** posture and position in the water column.
- **Value:** motionless drifting 500–2600 m above the seafloor. No number for buoyancy.
- **Method:** ROV and towed-camera video.
- **Citation:** Golikov et al. 2023, *Proc. R. Soc. B* 290:20230640, doi:10.1098/rspb.2023.0640.
- **Quoted (verbatim):** "The octopods were encountered with their web spread wide, motionless and drifting in the water column 500–2600 m from the seafloor."
- **Quoted (paraphrase):** "drifting in the water column may be an energetically efficient way of transportation".
- **Status:** ABSTRACT ONLY. No sinking speeds were seen.

**C4. *Opisthoteuthis californiana* (benthic opisthoteuthid)**
- **Quantity:** behaviour after disturbance.
- **Value:** descends to the bottom with the web spread. This suggests it is slightly heavy; it is not a measurement.
- **Citation:** MBARI Deep-Sea Guide animal page, https://www.mbari.org/?p=83329. This is a popular source.
- **Quoted (verbatim):** "When the coast is clear, it stretches its webbed arms and parachutes back to the seafloor."
- **Status:** SEARCH SNIPPET ONLY.

**C5. *Opisthoteuthis grimaldii***
- **Quantity:** aquarium behaviour.
- **Value:** "bottom resting, flat-spreading, web-inversion and ballooning response" (verbatim). No buoyancy value.
- **Citation:** Villanueva 2000, *J. Mar. Biol. Ass. UK* 80:555–556. Cambridge URL: .../B3BE48EDB798962B70DA23C3AC24A977.
- **Status:** ABSTRACT ONLY.

**C6. *Opisthoteuthis calypso***
- **Quantity:** proximate composition.
- **Value:** protein and energy content "significantly lower than those observed for coastal octopods" (paraphrase). A fragment gave protein of about 3.7–4.5% of wet weight; that figure is unconfirmed.
- **Citation:** Rosa et al. 2013, *Mar. Biol.* 160:263–275, doi:10.1007/s00227-012-2084-5.
- **Status:** ABSTRACT ONLY, with a fragment.

**C7. Cirrates in general: tissue type**
- **Source 1:** Ziegler & Sagorny 2023, *Mar. Biol.* 170:152, doi:10.1007/s00227-023-04276-3.
  - Quoted (verbatim): "Many cirrates are composed of (semi-)gelatinous tissues".
  - Quoted (paraphrase): "elastic, fluid-rich, gelatinous tissues that are supposed to aid in maintaining neutral buoyancy".
  - Status: SEARCH SNIPPET ONLY. A supposition, not a measurement.
- **Source 2:** Roper & Brundage 1972, *Smithson. Contrib. Zool.* 121, doi:10.5479/si.00810282.121.
  - Quoted (verbatim): "Cephalopods, in general, are negatively buoyant".
  - Quoted (paraphrase): from trawl experience and how the animals stay off the bottom, the authors infer that at least some cirrates are nearly neutrally buoyant, helped by a large surface area relative to weight.
  - Status: SEARCH SNIPPET ONLY.
- **Source 3:** Aldred, Nixon & Young 1983, *Phil. Trans. R. Soc. B* 301:1–54, on *Cirrothauma murrayi*.
  - Quoted (paraphrase): the animal is "gelatinous and perhaps neutrally buoyant".
  - Status: SEARCH SNIPPET ONLY. I could not confirm the wording.
- **Source 4:** Collins & Villanueva 2006, *Oceanogr. Mar. Biol. Annu. Rev.* 44:277–322.
  - Quoted (paraphrase): opisthoteuthids are "primarily benthic"; grimpoteuthids and cirroctopodids are "benthopelagic"; cirroteuthids are "essentially pelagic but generally close to the sea floor".
  - Status: ABSTRACT ONLY. No buoyancy statement was seen.
- **Mechanism.** No ammonium measurement for any cirrate was found. Clements, Colleary, De Baets & Vinther 2017 (*Palaeontology* 60:1–14, doi:10.1111/pala.12267) state that vampyropods do not use ammonia (verbatim: "Both negatively and neutrally buoyant decabrachians use chemical buoyancy control (ammonia) whereas vampyropods do not."). Status: ABSTRACT ONLY. Any near-neutrality in cirrates must then come from watery gelatinous tissue, possibly with sulphate exclusion (see I3).

### *Vampyroteuthis infernalis*

**V1. Buoyancy**
- **Value:** neutral. No number.
- **Citation:** Hoving & Robison 2012, *Proc. R. Soc. B* 279:4559–4567, doi:10.1098/rspb.2012.1357 (PMC3479720).
- **Quoted (paraphrase of the abstract):** among the adaptations to the oxygen minimum zone are the "lowest mass-specific metabolic rate measured for any cephalopod" and "neutral buoyancy that reduces energy expenditure for swimming".
- **Status:** ABSTRACT ONLY. The method and source of the neutral-buoyancy claim were not seen.
- **Ammonium:** popular sources (Wikipedia and others) say it has "ammonium-rich gelatinous tissues closely matching the density of the surrounding seawater". I found no primary source, and Clements et al. 2017 contradict it (see C7). Treat it as **unsupported**.

**V2. Metabolism**
- Seibel, Thuesen, Childress & Gorodezky 1997, *Biol. Bull.* 192:262–278: the lowest mass-specific metabolic rate measured for a cephalopod. No density or water content was seen. ABSTRACT ONLY.

### Incirrate octopods

**I1. *Octopus* and *Eledone* (benthic, muscular)**
- **No measured density found.**
- Cheche 2017, arXiv:1702.00814, models *Eledone moschata* "by estimating the octopus body density, as 4% greater than sea water" (verbatim). This is a **modelling assumption**: its effective gravity of 0.38 m/s² equals 9.81 × (1 − 1/1.04). Status: SEARCH SNIPPET ONLY. Do not cite it as data.

**I2. *Ocythoe tuberculata* (pelagic; has a swimbladder)**
- **Value:** variable. The animal was "negatively buoyant when delivered to the laboratory and regained and lost buoyancy twice during captivity" (paraphrase).
- **Citation:** Packard & Wurtz 1994, *Phil. Trans. R. Soc. B* 344:261–275, doi:10.1098/rstb.1994.0065.
- **Status:** ABSTRACT ONLY.

**I3. Gelatinous oceanic octopods (taxa not named)**
- **Quantity:** mechanism. No number.
- **Citation:** Clarke, Clarke, Holmes & Waters 1985, *J. Mar. Biol. Ass. UK* 65:983–986. It cites Denton & Shaw 1961, *J. Physiol.* 161:14–15P, "The buoyancy of gelatinous marine animals".
- **Quoted (paraphrase):** "some oceanic octopods have very watery tissues in which lighter chloride ions replace sulphate ions".
- **Status:** SEARCH SNIPPET ONLY.

**I4. *Japetella diaphana***
- **Value:** buoyant; drifts with currents; "cannot rest on the seafloor". Verbatim from MBARI: "A buoyant gelatinous body means this octopus can drift with the currents."
- **Citation:** MBARI page https://www.mbari.org/?p=130693. This is a popular source.
- **Status:** SEARCH SNIPPET ONLY.

### Loliginid and ommastrephid squids: negatively buoyant, swim to stay up

**S1. *Lolliguncula brevis* (Loliginidae)**
- **Quantity:** negative buoyancy, in percent.
- **Value:** about 3.4–4.0%.
- **Method:** not seen. It is unclear whether the value was measured in this paper or cited from elsewhere.
- **Citation:** Bartol, Mann & Patterson 2001, *J. Exp. Biol.* 204:3639–3653, doi:10.1242/jeb.204.21.3639.
- **Quoted (verbatim):** "negative buoyancy is approximately 3.4–4.0 % in brief squid".
- **Status:** SEARCH SNIPPET ONLY. Two searches found this sentence; a third, run on the paper's DOI, did not.
- **Companion paper:** Bartol, Patterson & Mann 2001, *J. Exp. Biol.* 204:3655–3682.
  - Quoted (verbatim): "At low speeds, negatively buoyant brief squid generated lift and/or improved stability by positioning the mantle and arms at high angles of attack, directing high-speed jets downwards (angles > 50°) and using fin activity."
  - Status: ABSTRACT ONLY. It used seawater density 1023 kg/m³.

**S2. *Todarodes pacificus* (Ommastrephidae)**
- **Quantity:** density contrast g, which is ρ_animal/ρ_sw.
- **Value:** g = 1.029, with sound-speed contrast h = 1.041. That is about 2.8% of weight in air.
- **Method:** "measured from the displacement volume and wet weight" (verbatim).
- **Citation:** Kang, Iida, Mukai & Kim 2006, *Fish. Sci.* 72:728–736, doi:10.1111/j.1444-2906.2006.01211.x.
- **Status:** SEARCH SNIPPET ONLY, and **unconfirmed**. One search returned "mean values ... g = 1.029 and h = 1.041". A search for those exact values did not find them again.

**S3. *Todarodes pacificus* (surume ika), acoustic-model parameters**
- **Value:** density minimum 1.010, average 1.028, maximum 1.045 g/cm³, against seawater at 1.025.
- **Citation:** Hokkaido University, "Studies on Acoustic Target Strength of Squid VI. Simulation...", *Mem. Fac. Fish. Hokkaido Univ.* 41(1):32–42, https://eprints.lib.hokudai.ac.jp/repo/huscap/all/24047/41(1)_P32-42.pdf.
- **Quoted (verbatim table row):** "Squid Ave. 0.16 0.16 1.028 1510".
- **Status:** SEARCH SNIPPET ONLY. It is **unclear whether these are measurements or a model's input range**. The average implies only about 0.3% heavier, which does not agree with S1, S2 and S4. Low weight.

**S4. *Illex illecebrosus* (Ommastrephidae)**
- **Value:** "negatively buoyant (3-4%)".
- **Citation:** attributed to a NAFO document by Webber & O'Dor (NAFO Sci. Coun. Studies 9, https://www.nafo.int/Portals/0/PDFs/Studies/s9/webber.pdf).
- **Status:** **UNCONFIRMED**. Search results attributed this phrase to that document twice. A dedicated exact-phrase search did not find it, and its summary suggested the 3–4% might be a different quantity.
- **Related:** O'Dor 1988, *J. Exp. Biol.* 137:421–442 ("The forces acting on swimming squid") lists negative buoyancy among its keywords. No value was seen. ABSTRACT ONLY.

**S5. Squids in general: two groups**
- **Quantity:** weight in seawater ÷ weight in air.
- **Value:** a threshold of more than 2% means a squid must swim to avoid sinking. 14 of 26 families contain squids appreciably denser than seawater; at least 12 families are near neutral through ammonium. Families named as over 2%: *Ancistrocheirus*, Brachioteuthidae and Ctenopterygidae. *Loligo forbesi* and *Todarodes sagittatus* were examined, but their values were not seen.
- **Method:** weighing fresh animals in air and in seawater.
- **Citation:** Clarke, Denton & Gilpin-Brown 1979, *J. Mar. Biol. Ass. UK* 59:259–276, doi:10.1017/S0025315400042570.
- **Quoted (verbatim):** "Squids of one group are considerably denser than sea water and must swim to stop sinking; squids in the other group are nearly neutrally buoyant."
- **Quoted (fragment):** "In the Ancistrocheirus, Brachioteuthidae and Ctenopterygidae, the ratio of weight in sea water over weight in air is greater than 2%".
- **Quoted (paraphrase):** squids above 2% "must swim actively to prevent sinking".
- **Status:** SEARCH SNIPPET ONLY. The fragments come from the PDF text, which I could not open.

### Ammoniacal squids (cranchiids, histioteuthids, chiroteuthids): near neutral

**A1. Cranchiids, including *Helicocranchia pfefferi***
- **Quantity:** density of the coelomic fluid. The coelom is about two-thirds of body volume.
- **Value:** 1.010–1.012 g/ml, against seawater at about 1.026.
- **Method:** density bottle; artificial NaCl–NH₄Cl solutions matched the fluid.
- **Citation:** Denton, Shaw & Gilpin-Brown 1958, "Bathyscaphoid squid", *Nature* 182:1810–1811, doi:10.1038/1821810a0.
- **Quoted (verbatim):** "density-bottle measurements gave densities between 1.010 and 1.012, which accounted quantitatively for the buoyancy equilibria of the squid"; "the fluid had a density about mid-way between that of distilled and sea water"; "of the common ions only ammonium can give a solution isotonic with sea water but of the density found".
- **Status:** SEARCH SNIPPET ONLY.
- **Follow-up:** Denton, Gilpin-Brown & Shaw 1969, *Proc. R. Soc. B* 174:271–279, doi:10.1098/rspb.1969.0093. No abstract text was seen.

**A2. Histioteuthids, cranchiids, chiroteuthids; *Bathyteuthis***
- **Quantity:** NH₄⁺ content.
- **Value:** "High NH4+ levels were confirmed for histioteuthid, cranchiid, and chiroteuthid and related squids" (verbatim). *Bathyteuthis abyssicola* and *B. berryi* "contained very little ammonium but rather contained large quantities of an as yet unidentified cation" (verbatim).
- **Method:** ion chromatography.
- **Citation:** Seibel, Goffredi, Thuesen, Childress & Robison 2004, *J. Exp. Mar. Biol. Ecol.* 313:375–387, doi:10.1016/j.jembe.2004.08.015.
- **Status:** ABSTRACT ONLY. **No whole-animal densities were seen.** I could not tell whether the paper includes any octopods or *Vampyroteuthis*.
- **Related:** Clarke et al. 1979 (S5) give the ammonium concentration in special tissues: it "can approach half molar" (paraphrase). Pratt & Anderson 2025, *J. Mollusc. Stud.* 91(3):eyaf013, doi:10.1093/mollus/eyaf013, infer that ammonium buoyancy evolved nine separate times in Oegopsida and correlates with depth. ABSTRACT ONLY.

### Cuttlefish and *Spirula*: shell lift balances dense tissue

**X1. *Sepia officinalis***
- **Quantity:**
  - cuttlebone volume fraction;
  - cuttlebone density;
  - density of the animal without its bone.
- **Value:**
  - the bone is about 9.3% of body volume;
  - bone density is about 0.6 (mean 0.60, SD 0.06, N = 38);
  - without the bone the animal is about 4% denser than seawater.

  I checked the last figure: (1.026 − 0.093 × 0.6)/0.907 = 1.070, which is 4.3% heavier.
- **Method:** weighing; bone density measured.
- **Citation:** Denton & Gilpin-Brown 1961, *J. Mar. Biol. Ass. UK* 41:319–342, doi:10.1017/S0025315400023948, https://plymsea.ac.uk/id/eprint/2137.
- **Quoted (verbatim):** "The excess weight in sea water of the living tissues of Sepia officinalis (L.) is approximately balanced by the cuttlebone, which accounts for about 9·3% of the animal's volume."; "The density of cuttlebone varies around 0·6."
- **Quoted (paraphrase or verbatim, unclear):** "The cuttlefish without its cuttlebone would be about 4% denser than sea water."
- **Status:** ABSTRACT ONLY.
- **Companion paper (same year):** the animal can "make itself more or less dense than sea water" by moving liquid in or out of the bone (paraphrase).

**X2. *Spirula spirula***
- **Value:** close to neutral when fresh.
- **Citation:** Denton, Gilpin-Brown & Howarth 1967, *J. Mar. Biol. Ass. UK* 47:181–191. Cambridge URL: .../33B5D6470FA4EEE0481DE80007015B4E.
- **Quoted (verbatim):** "Spirula spirula (L.) when freshly caught was found to be close to neutral buoyancy."
- **Status:** ABSTRACT ONLY. The follow-up is Denton & Gilpin-Brown 1971, *J. Mar. Biol. Ass. UK* 51:363–373.

**X3. Context: *Nautilus macromphalus***
- **Value:** "a weight in sea water of about 0–2% of its weight in air" when freshly caught (verbatim).
- **Citation:** Denton & Gilpin-Brown 1966, doi:10.1017/S0025315400033440.
- **Status:** SEARCH SNIPPET ONLY.

### Non-cephalopod analogue for gelatinous tissue

**F1. Deep-sea fishes (9 species)**
- **Value:** gelatinous tissue is 96.53 ± 1.78% water, and "almost all gelatinous tissues floated in cold seawater" (paraphrase).
- **Citation:** Gerringer et al. 2017, *R. Soc. Open Sci.* 4:171063 (NOAA repository copy noaa/27875).
- **Status:** SEARCH SNIPPET ONLY.
- **Relevance:** it shows that very watery tissue can be at or below seawater density. It is fish tissue, not cephalopod tissue.

### Still-water sinking rates

None found for any coleoid, alive or dead. Hoving, Bush, Haddock & Robison 2017 (*Proc. R. Soc. B* 284:20172096, on squid carcasses on the seafloor) gave no sinking speed in the abstract. A *Nautilus* shell sinking speed of about 30 cm/s (*Paleobiology*) is for a rigid shell and does not transfer.

## Derived estimate for a cirrate-like body (mine, not published)

Inputs:
- Whole-body water: 92–95% of wet mass (C2).
- Body fluid like seawater: 3.5% salt by mass, density 1.026.
- The rest is organic matter at about 1.35 g/cm³, typical of protein. Lipid at about 0.93 g/cm³ would lower the result.

Water plus salts is W/0.965 of wet mass. Organic matter is the remainder.

| water W | organic fraction | body density | weight in water ÷ weight in air |
|---|---|---|---|
| 0.95 | 0.016 | 1.0298 | 0.37% |
| 0.92 | 0.047 | 1.0376 | 1.12% |

Cross-check against C2's carbon content: 9–22% carbon of dry mass is about 20–48% organic matter in the dry mass. With dry mass 5–8% of wet mass, organic matter is about 1–4% of wet mass, which agrees with the table.

Fluid that excludes sulphate (I3), or any ammonium, lowers these numbers. On these assumptions the excess is below about 1% before any ionic lift. This is why I put the defensible ceiling near `delta` = 0.01.

A muscular incirrate or squid body is denser, at about 3–4% (S1, X1). The reason is a higher organic fraction, about 15–20% protein. That last figure is my general knowledge; I found no source for it in this session.

## What this means for the hold behaviour (`hold_sink/sink.out`)

With no action:
- `delta` 0.005: the body sinks 5.3 m in 40 s (0.13 m/s at the end);
- `delta` 0.01: 7.6 m;
- `delta` 0.02: 10.9 m.

The literature supports 0–0.01 for a cirrate; 0.02 and above is the squid range.

No published sinking rate exists to check 0.13 m/s against. The drifting reports in C1–C3 are qualitative and short, so they cannot exclude a slow sink of a few cm/s.

`delta` around 0.005 can be written up as:

> near neutral, slightly heavy; consistent with passive drifting in *Cirroteuthis*, *Grimpoteuthis* and *Stauroteuthis* and with *Opisthoteuthis* settling to the bottom; no cirrate density has been measured.

`delta` 0.02–0.04 should be described as the muscular-squid case, not as cirrate data.
