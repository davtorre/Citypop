#Settings
##Title: Synthetic Populations for Agent-Based Models
##BMargin: EOSC SIESTA · ISI Foundation
##Style: seminar
##MathJax: yes
##Python: ../../Siesta/SiestaWP14/.venv/bin/python
##Sections: Why, Problem, Game, Method, Data, Validation, Limitations, Use
##Css:
.card.tv-pop { position: absolute; left: 100px; top: 380px; width: 1004px; box-sizing: border-box; z-index: 5; box-shadow: 0 18px 48px rgba(23,55,83,.22); background: #fff; }
.card.tv-pop p { font-size: 22px; }
.card.tv-pop mjx-container[display="true"] { font-size: 120%; margin: 8px 0 14px; }
.key.k1 :is(th, td):nth-child(1), .key.k2 :is(th, td):nth-child(2), .key.k3 :is(th, td):nth-child(3),
.key.k4 :is(th, td):nth-child(4), .key.k5 :is(th, td):nth-child(5) { background: var(--accent-bg); color: var(--accent); }
.tight td, .tight th { padding-top: 6px !important; padding-bottom: 6px !important; }
.mini td, .mini th { font-size: 17px !important; padding: 6px 10px !important; }
.mini th { font-size: 14px !important; }
.mono td { font-family: "IBM Plex Mono", ui-monospace, monospace; }
.card.small-text p, .card.small-text li { font-size: 19px; }
.eq p { font: 400 30px/1.4 var(--serif); color: var(--ink); }
.big p { font: 600 30px/1.3 var(--display); color: var(--ink); text-wrap: balance; }
.photo.fit img { max-height: 520px; width: auto; max-width: 100%; margin: 0 auto; }
.photo.fit-s img { max-height: 430px; width: auto; max-width: 100%; margin: 0 auto; }
.photo.fit-xs img { max-height: 268px; width: auto; max-width: 100%; margin: 0 auto; }

<!-- ================================================================================================== data
  v  assets/validation/validation.json  every ground-truth table against the synthetic population
                                         (scripts/siesta_validation.py; re-run it after a new population)
  d  scripts/seminar_data.py            a few real rows of each preprocessed table, the DAG (siesta_dag.canvas),
                                         and the numbers derived from v
  m  ../../abm/.../numbers.json          Model 2a results (abm, PM-060)
  sc assets/validation/setting_contacts.json  co-presence in schools, universities, workplaces vs Prem 2017 /
                                         Mistry 2021 (scripts/setting_contacts.py, ~30 s)
  Build:  cd ../../animate && python3 deck/build.py ../citypop/seminar/siesta_seminar.tt.md -o ../citypop/seminar/siesta_seminar.html
  The HTML must stay in seminar/: the replay and the video embeds resolve their files from there. -->
#Data: v {src=assets/validation/validation.json}
#Data: d {src=scripts/seminar_data.py}
#Data: sc {src=assets/validation/setting_contacts.json}
##Inputs: scripts/seminar_data.py, siesta_dag.canvas, assets/validation/validation.json, ../../Siesta/SiestaWP14/data/preprocessed_data/*.parquet, ../../Siesta/SiestaWP14/data/preprocessed_data/*.csv
#Data: m {src=../../abm/docs/presentations/model_2a_report_assets/numbers.json}

#MainSlide: Title
##Top: Seminar · ISI Foundation
##Title:
Synthetic populations
##Subtitle:
Reconciling scattered data into one population, with results for Italy
##Authors: **Davide Torre**, Mattia Mazzoli, Daniela Paolotti · ISI Foundation

<!-- notes: Welcome. Today: what a synthetic population is, why so many models need one, how people have built
them, and how we build one for Italy. There is a short game in the middle, and at the end an application: a
heatwave in Rome. -->

---

#BodySlide: Definition
##Section: Why
##Name: Definition
##SlideTop: The problem
##SlideTitle: What is a synthetic population?

##BodyText: {class=take}
A realistic representation of a population: a list of agents, each with its features. How *realistic* it is depends on **which data** we ask it to reproduce, and **how well** it reproduces them.

##Column: L 1
##PopUpCard: 2
###Title: Which data
###Text: The features we choose to model, and the sources that describe them.
##Column: R 1
##PopUpCard: 3 {class=red}
###Title: How well
###Text: The error between the population and each source it must match.

<!-- notes: This is the definition I will use today. A synthetic population is not the real population, and it is
not a random one: it is realistic with respect to something. Two choices: which data we ask it to reproduce, and
how well it reproduces them. Realism is not absolute; it is relative to the data we select. -->

---

#BodySlide: Why
##Section: Why
##Name: Why it matters
##SlideTop: Why it matters
##SlideTitle: Every agent-based model starts by deciding who the agents are

##PopUpCard: epi 1,1,1 {class=top}
###Kicker: Epidemics
###Title: Who meets whom
###Text:
Households, schools, workplaces give the contact matrices.
- Little Italy: Iozzi et al. 2010
- 26 countries: Fumanelli et al. 2012
- Spatial-explicit urban networks: Celestini et al. 2022; Eubank et al. 2004

##PopUpCard: mob 2,2,1 {class=top steel}
###Kicker: Mobility
###Title: Each agent's day
###Text:
Who lives with whom decides who drives and who takes the children to school.
- MATSim: Horni, Nagel, Axhausen 2016
- Paris, open data: Hörl and Balac 2021
##PopUpCard: dem 3,3,1 {class=top orange}
###Kicker: Demography
###Title: Households, not head counts
###Text:
Projections of a population that does not exist yet, for "what if" policies.
- Canada 2021–2030: Prédhumeau et al. 2023
##PopUpCard: llm 4,4,1 {class=top red}
###Kicker: …and beyond
###Title: Generative agents
###Text:
25 language-model agents in a small town (Park et al. 2023). Their identities are **written by hand**.

<!-- notes: One slide for the motivation, four fields. Epidemics: transmission happens in households, schools and
workplaces, so the model needs the people inside them (Little Italy, Ajelli's comparison of an agent-based model
with GLEaM, Fumanelli's 26 countries). Mobility: activity-based simulators such as MATSim play out each agent's
day; the forecast is bounded by the population (Hörl and Balac built Paris from open data). Demography:
Prédhumeau and colleagues release Canada for 2021, 2023 and 2030, validated on the 2021 census. And beyond:
generative agents are written by hand; at city scale someone has to decide who they are. -->

---

#BodySlide: Families
##Section: Why
##Name: State of the art
##SlideTop: What others have done
##SlideTitle: Two families of methods, both reconciling the data

##Column: L 1
##PopUpCard: {class=top}
###Tag: reconstruction
###Title: Synthetic reconstruction
###Text:
Fit a joint table to the published margins, then draw agents from it.
- IPF: Deming and Stephan 1940; Beckman et al. 1996
- IPU, households and persons together: Ye et al. 2009

**+** fast, scales to countries\
**−** real-valued weights; zero cells stay zero; margins that disagree stall it; degeneracy of the synthesised population
##Column: R 1
##PopUpCard: 2 {class=top red}
###Tag: optimization
###Title: Combinatorial optimization
###Text:
Pick real households from a sample and swap them until the area totals fit.
- Hill climbing, genetic algorithms, simulated annealing: Williamson et al. 1998
- Creating households respecting populations marginals: Guarino et al. 2021

**+** whole households; many solutions\
**−** the search grows combinatorially; hard at national scale; hard to fully satisfy marginals
##Band:
##BodyText: {class=cite}
Review: Chapuis et al. 2022, *Generation of synthetic populations in social simulations*

<!-- notes: Synthetic reconstruction adjusts a contingency table until its margins agree with the published ones,
then samples agents. IPU does households and persons at once. Fast, but weights are real numbers, a combination
absent from the seed can never appear, and inconsistent margins can stop it converging. Combinatorial optimization
picks whole households from the microsample and swaps them; integer households and many solutions, but the search
explodes with size. Both are ways to reconcile sources that disagree on scale, resolution or year. -->

---

<!-- #BodySlide: Goals {class=dark}
##Section: Problem
##Name: Goals
##SlideTop: This seminar
##SlideTitle: What we want to do today

##Column: A 1
##PopUpCard: 1
###Kicker: one
###Title: Define the problem rigorously
##Column: B 1
##PopUpCard: 2 {class=orange}
###Kicker: two
###Title: Propose a methodology
##Column: C 1
##PopUpCard: 3 {class=steel}
###Kicker: three
###Title: Check it on Italy, source by source
##Column: D 1
##PopUpCard: 4 {class=red}
###Kicker: four
###Title: Use it: a heatwave in Rome

<!-- notes: Four things. Define the problem more rigorously than "a realistic population". Propose a methodology
that follows from it. Check the result against every source it used. And use it in an agent-based model. -->

--- -->

#BodySlide: FormalK
##Section: Problem
##Name: The object
##SlideTop: Introduction · the object
##SlideTitle: We want a table K, one row per agent

##Column: L 1 {style=gap:22px}
##PopUpCard: 2
###Kicker: Features and their domains
###Text: $X_k \in \mathcal{X}_k$, for $k = 1, \dots, D$
##PopUpCard: 3
###Kicker: The state space
###Text: $\Omega = \mathcal{X}_1 \times \mathcal{X}_2 \times \cdots \times \mathcal{X}_D$
##PopUpCard: 4 {class=red}
###Kicker: The population
###Text: $K \in \Omega^N$, rows i.i.d. from $X \sim P$ on $\Omega$
##Column: R 0.9
##Table: K 1 {class=tight}
| tract | age | sex | household | … |
|---|---:|:-:|:-:|:-:|
| t042 | 34 | F | h1 | … |
| t042 | 36 | M | h1 | … |
| t042 | 8 | M | h1 | … |
| t042 | 71 | F | h2 | … |
###Caption: $K_{jk}$: feature $k$ of agent $j$ (rows are illustrative)

<!-- notes: D features, each with its domain. Omega is their product. A population is a matrix K with N rows,
entry K_jk is feature k of agent j. The ideal: rows are independent draws of X with joint distribution P. If we
had P we would just sample. We will see that this is exactly what we do not have. -->

---

#BodySlide: FormalP
##Section: Problem
##Name: Reconciliation
##SlideTop: Introduction · dealing with data
##SlideTitle: P is nowhere to be found: we only see slices of it

##Table: slices 2 {class=tight}
| source | what it counts | where it lives |
|---|---|---|
| $D_1$ | people by age and sex | census tract |
| $D_2$ | household compositions | macroregion |
| $D_3$ | commuting flows | pair of municipalities |

##PopUpCard: 3 {class=gold, style=margin-top:24px}
###Kicker: The problem
###Text: find $K$ such that $T_s(K) \approx D_s$ for every source $s$, with $T_s : \Omega^N \to \Omega_s$ the map that counts or recodes the population into the space of source $s$. Generation is a **reconciliation** problem.
##PopUpCard: 4 {class=red, style=margin-top:24px}
###Kicker: Concistency
###Text: The same population must explain all the observation. The reconciliation is *constrained* to the population.
Hard constraints define what is feasible. Soft constraints express what we want to match as closely as possible.


<!-- notes: Nobody publishes P. We have empirical slices of it: census tables, microdata samples, OD matrices,
each with its own features, categories, resolution and year. To compare we need maps T_s from our population to
the space of source s: count people by age and sex per tract, households by composition per region, commuters
per pair of municipalities. Then: find K whose image under every T_s matches D_s. Reconciliation: the sources
are partial, at different scales, and sometimes they disagree. -->

---

<!-- #BodySlide: ItsAllILP
##Section: Problem
##Name: Reconciliation
##SlideTop: Introduction · dealing with data
##SlideTitle: A population is a constraint problem

##Column: L 1
##PopUpCard: 1
###Kicker: Observations
###Title: Partial views of reality
###Text: Census counts, household samples, commuting flows…
##PopUpCard: 2 {class=steel}
###Kicker: Decisions
###Title: Discrete choices
###Text: Which agents, households and attributes do we assign?
##PopUpCard: 3 {class=gold}
###Kicker: Constraints
###Title: Consistency across sources
###Text: The same population must explain all observations.

##BodyText: 1 {class=eq}
$$\text{Find } K \quad \text{such that} \quad T_s(K) \approx D_s \;\; \forall s$$

##BodyText: 2 {class=cite}
Hard constraints define what is feasible. Soft constraints express what we want to match as closely as possible.

--- -->

#BodySlide: ExA
##Section: Problem
##Name: Example A
##SlideTop: Example A · Ω = tract × age × sex · easy
##SlideTitle: Agents in census tracts: the source is the joint we need

##Column: L 1.2
##Table: want 1 {class=tight}
| tract | age | sex |
|---|:-:|:-:|
###Caption: What we want: K, one row per agent

##Table: have 2 {class=tight}
| tract 3037 | 10–14 | 15–19 | 25–29 | 65–69 | 75+ |
|---|--:|--:|--:|--:|--:|
| M | 1 | 0 | 3 | 2 | 0 |
| F | 0 | 1 | 1 | 2 | 1 |
###Caption: What we have: ISTAT census tracts 2021, residents by age and sex. Tract 001272 0003037, Turin
##Column: R 2.2
##Table: obtain 3 {class=tight}
| tract | age | sex |
|---|:-:|:-:|
| …3037 | 10–14 | M |
| …3037 | 25–29 | M |
| …3037 | 75+ | F |
| …3037 | 15–19 | F |
###Caption: What we get: K, one row per agent

##Band:
##BodyText: 4 {class=big}
Nothing to reconcile: for each tract, create one agent per person counted.

---

#BodySlide: ExM
##Section: Problem
##Name: Example A′
##SlideTop: Example A′ · Ω = tract × sex × integer age · medium
##SlideTitle: An exact age: each source is fine where the other is coarse

##Column: L 1.1 {style=gap:22px}
##Table: d1 1,1,1 {from=d.exm_d1, class=tight, until=3}
###Caption: D₁ · ISTAT census tracts 2021, residents by sex and 16 age classes. **Fine in space, coarse in age.**
##Table: d2 2,1,2 {from=d.exm_d2, class=tight, until=3}
###Caption: D₂ · ISTAT POSAS 2021, residents by sex and single-year age, per municipality. **Coarse in space, fine in age.**

##Table: d1u 3,1,1 {from=d.exm_d1u, class=mini key k2 k3 k4, until=4}
###Caption: D₁, one row per person. The tract gets its municipality: **key** = (municipality, sex, age class).
##Table: d2u 3,1,2 {from=d.exm_d2u, class=mini key k1 k2 k4, until=4}
###Caption: D₂, one row per person. The age gets its class: the same **key**.

##Table: al 4,1,1:2 {from=d.exm_al, class=mini key k1 k2 k3}
###Caption: One table, aligned on the key: D₁ brings the tract, D₂ the age. Turin · M · 25–29 has {{d.exm_n.d1M:,d}} rows in D₁ and {{d.exm_n.d2M:,d}} in D₂: {{d.exm_n.diffM:,d}} to bootstrap or drop.

##BodyText: 6,1,3 {class=big}
Data is coherent[?]{.red step=7}[. ]{until=7} No[,]{.red step=7}[ ]{until=7} assumption[s]{.red step=7} needed[!]{.red step=7}[.]{until=7}

##Column: R 
##PopUpCard: 3 {class=top}
###Kicker: 1 · Transform
###Text: Give both the same key $g$ = (municipality, sex, age class): the tract gets its municipality, the age its class.
##PopUpCard: 4 {class=top orange}
###Kicker: 2 · Align
###Text: In every group, count both sides; adjust the one we trust less: too few rows, bootstrap; too many, drop at random.
##PopUpCard: 5 {class=top red}
###Kicker: 3 · Shuffle
###Text: Shuffle inside each group and pair the rows one to one: (Turin, 3037, M, 25–29) ↔ 27.

<!-- notes: Same agents, but the age as an integer. Two sources: tracts (fine in space, coarse in age) and POSAS
(coarse in space, fine in age). Neither has what we want; together they do. Transform: add a common key.
Align: equal counts per group, by bootstrapping or dropping. Shuffle: pair one to one. Group counts match exactly;
within a group, who gets which value is random. This recipe comes back: transform, align, shuffle. -->

---

#BodySlide: ExB
##Section: Problem
##Name: Example B
##SlideTop: Example B · Ω = tract × age × sex × household · hard
##SlideTitle: Agents who live together: two units and two scales

##Column: L 1
##PopUpCard: 1
###Kicker: ISTAT census tracts 2021
###Title: Exact, per tract, but nobody lives with anybody
###Text: Residents by age and sex; dwellings by size. Tract 3037: 20 residents; dwellings of size 1 → 4, 2 → 3, 3 → 2, 4 → 1.
##PopUpCard: 2 {class=red}
###Kicker: ISTAT household microsample
###Title: Real compositions, at macroregion scale
###Text: A 2% sample, representative only for five macroregions. North-West: the most common household is a woman aged 75+ alone, 7.1%.
##Column: R 0.8 {style=align-self:center}
##BodyText: 3 {class=take}
Which 10 households live in tract 3037?

---

#BodySlide: Tract
##Section: Method
##Name: One tract, two scales
##SlideTop: Methodology · one real tract, two scales · Turin, North-West
##SlideTitle: Reconciliation at different scales

##LoadImage: assets/img/istat_nesting_turin.png 1,1:,1
###Alt: Italy's six ISTAT levels shown for Turin
###Caption: **Hard** at level 1, the census tract: $b_t$, exact. **Soft** at level 5, the macroregion: $H_r$, the household mix of the 2% microdata.
##Table: bta 2,1,2 {class=mini}
| $b_t$ | 10–14 | 15–19 | 20–24 | 25–29 | 35–39 | 45–49 | 50–54 | 55–59 | 60–64 | 65–69 | 75+ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| M | 1 | | 1 | 3 | 1 | | 3 | | | 2 | |
| F | | 1 | | 1 | 1 | 1 | | 1 | 1 | 2 | 1 |

##Table: bts 2,1,3 {class=mini}
| $s$ | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| | 4 | 3 | 2 | 1 | 0 | 0
###Caption: Tract 001272 0003037.

##Table: xt 3,2,2: {class=mini}
| rank | Household configuraitons | expected share |
|:-:|---|:-:|
| 1 | F75 alone | 7.1% |
| 2 | F70 alone  | 2.7% |
| 3 | F75+M75  | 2.1% |
###Caption: top 3 household configuration in North-West region

---

#BodySlide: Game {class=dark}
##Section: Game
##Name: Let's play
##SlideTop: Interlude
##SlideTitle: Let's play CityPop

##Column: L 0.8
##LoadImage: assets/img/citypop_game_art.png
###Alt: CityPop artwork: three dashed lines converging on a blue circle
##Column: R 1.2 {style=align-self:center;gap:28px}
##BodyText: {class=take}
Rebuild a population, household by household, so that it matches the census.
##BodyText:
[**Play** → localhost:8765](http://localhost:8765/)
##BodyText: {class=cite}
<!-- Start the game first: `cd ../the_citypop_game && python3 -m http.server 8765` -->

<!-- notes: CityPop gives you a census tract and its numbers, and you fill it with households until every counter
is green. I solve the levels live; then we look at what is behind it. [Switch to the game window.] -->

---

<!-- #BodySlide: Levels
##Section: Game
##Name: Four levels
##SlideTop: CityPop · what each level shows
##SlideTitle: Hard counters, no solution, many solutions, a soft target

##Table: lv 1 {class=tight}
| level | the data | solutions | what it shows |
|---|---|:-:|---|
| 1 · Respect the data | 1 woman; one 1-person home | 1 | the census counters are **hard**: every one must match |
| 2 · No solution | 1 man, 1 woman, 1 child; homes of 1 and 2 | 0 | sources can be **incompatible** even when totals agree |
| 3 · More solutions | 2 men, 2 women; two 1-person homes, one couple | 3 | a solution is not **the** solution |
| 4 · Many solutions | two tracts + a target mix over both | many | **soft** information chooses; it holds for the sum only |
###Reveal: rows

<!-- notes: Level 1: unique. Level 2: three people from the census of individuals, three from the household
survey, totals agree, but a child cannot live alone and the only home with a child has three people: the feasible
set is empty, and in real data this happens. Level 3: a couple and two singles, or two men alone and two women
together, or the reverse: the data do not determine the population. Level 4: two tracts, each with its hard
constraints, and a target distribution valid for both together: this is exactly the microsample in Italy. -->

--- -->

<!-- #BodySlide: Behind
##Section: Game
##Name: Behind level 3
##SlideTop: What is behind it · level 3 as $A_h x = D_h$
##SlideTitle: Six unknowns, three independent equations, three integer points

##Column: L 1.3
##Table: A 1 {class=tight}
| counter | M | F | MM | FF | MF | MF+C | $D_h$ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| men | 1 | 0 | 2 | 0 | 1 | 1 | 2 |
| women | 0 | 1 | 0 | 2 | 1 | 1 | 2 |
| children | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| size 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 |
| size 2 | 0 | 0 | 1 | 1 | 1 | 0 | 1 |
| size 3 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
###Caption: Columns: household types, the unknowns $x$. Rows: one counter each.
##Column: R 1 {style=gap:16px}
##PopUpCard: 2
###Kicker: 6 → 5 → 2
###Text: No children forces MF+C = 0; one equation is redundant (people = size 1 + 2 × size 2). 5 unknowns, 3 equations: 2 free directions.
##PopUpCard: 3 {class=red}
###Kicker: 3 points
###Text: M+F+MF · M+M+FF · F+F+MM. The soft target picks among them.

--- -->

#BodySlide: Method
##Section: Method
##Name: The method
##SlideTop: Methodology · from the game to Italy
##SlideTitle: Integers that match every tract, steered towards the regional mix

##BodyText: 1 {class=eq}
$$\min_{x} \Big\lVert \sum_{t \in r} x_t - N^s_r p(H_r | s) \Big\rVert \quad \text{s.t.} \quad C\,x_t = b_t, \;\; x_t \in \mathbb{Z}_{\ge 0} \;\; \forall t \in r$$
##Table: dict 2 {class=tight}
| in the game | in Italy | |
|---|---|---|
| your clicks | $x_t$: households of each of 6,576 types in tract $t$ | unknown |
| the counters | $C x_t = b_t$: residents by sex × age class, dwellings by size | **hard** |
| the target | $p(H_r \| s)$ probability of household $H$ in region $r$ given the size $s$; 2% microdata | **soft** |
| you | an integer program per tract (HiGHS) + simulated annealing | solver |
###Reveal: rows
##BodyText: 6 {class=cite}
$N^s_r$ is households of size $s$ in macroregion $r$.

<!-- notes: The dictionary between the game and the real problem. Clicks become x_t; counters become C x_t = b_t,
each column of C says which people a household type contains; the target becomes H_r; and instead of you, each
tract is a small integer program and a simulated annealing re-solves tracts, accepting moves that bring the
regional shares closer to H_r. Exact at tract level whenever the counts are feasible; the mix is approached. -->

---

<!-- ##Table: bt 2,1,2 {class=mini}
| $b_t$ | 10–14 | 15–19 | 20–24 | 25–29 | 35–39 | 45–49 | 50–54 | 55–59 | 60–64 | 65–69 | 75+ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| M | 1 | | 1 | 3 | 1 | | 3 | | | 2 | |
| F | | 1 | | 1 | 1 | 1 | | 1 | 1 | 2 | 1 |
###Caption: Tract 001272 0003037: 20 residents; dwellings of size 1 → 4 · 2 → 3 · 3 → 2 · 4 → 1
##Table: xt 3,2,2 {class=mini}
| size | the 10 households placed, $C x_t$ | n |
|:-:|---|:-:|
| 1 | F25 · M25 · M50 ×2 | 4 |
| 2 | F60+M65 · F65+F75 · F65+M35 | 3 |
| 3 | F35+M10+M20 · F55+M25+M65 | 2 |
| 4 | F15+F45+M25+M50 | 1 |
##BodyText: 4,1:,3 {class=cite}
$H_r$, North-West: F75 alone 7.1% · F70 alone 2.7% · F75+M75 2.1% (top 3 of {{d.shapes.hmix_types_nw:,d}} types). This tract has none: the target holds for the sum over the macroregion. -->

<!-- notes: Back to Italy: this is level four of the game at national scale. The hard information lives at level
one, the census tract; the soft information at level five, the macroregion. Here is one real tract in the north of
Turin. b_t is what ISTAT tells us: 20 residents by age and sex, 10 dwellings by size, nothing about who lives with
whom. The solver chooses x_t; each household type is a column of C. Adding up the ten households gives back the
census row exactly, and x_t is integer. Many solutions satisfy it, so the choice is steered by H_r. The most common
household of the North-West, a woman over 75 alone, is not in this tract: the target holds for the sum. -->

<!-- BACKUP (2026-11-30): the two slides merged above, "Italy" and "Tract", as they were. To restore one, copy it out
of this comment, turn the "<!~~ ... ~~>" notes back into HTML comments and "- - -" back into the slide separator.

#BodySlide: Italy
##Section: Method
##Name: Two scales
##SlideTop: Methodology · Italy
##SlideTitle: Two scales of data must agree at once

##PopUpCard: 1,1,1
###Kicker: Hard · level 1, census tracts
###Text: Residents by age and sex, dwellings by size: exact, for every tract.
##PopUpCard: 1,2,1 {class=red}
###Kicker: Soft · level 5, macroregions
###Text: Household mix from the 2% microdata, for five macroregions.
##LoadImage: assets/img/istat_nesting_turin.png 2,1:,2
###Alt: Italy's six ISTAT levels shown for Turin
###Caption: ISTAT nesting, shown for Turin: census tract → municipality → province → region → macroregion → nation

- - -

#BodySlide: Tract
##Section: Method
##Name: One tract
##SlideTop: Methodology · one real tract
##SlideTitle: The integer program fits each tract; annealing steers each macroregion

##Column: L 0.62
##LoadImage: assets/img/turin_tract.png 1
###Alt: Turin's 6,916 census tracts, tract 001272 0003037 in red
###Caption: Turin, 6,916 tracts. Red: tract 001272 0003037, North-West.
##Column: R 1.38 {style=gap:14px}
##Table: bt 2 {class=mini}
| $b_t$ | 10–14 | 15–19 | 20–24 | 25–29 | 35–39 | 45–49 | 50–54 | 55–59 | 60–64 | 65–69 | 75+ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| M | 1 | | 1 | 3 | 1 | | 3 | | | 2 | |
| F | | 1 | | 1 | 1 | 1 | | 1 | 1 | 2 | 1 |
###Caption: Census counts of the tract: 20 residents; dwellings of size 1 → 4 · 2 → 3 · 3 → 2 · 4 → 1
##Table: xt 3 {class=mini}
| size | the 10 households the solver placed, $C x_t$ | count |
|:-:|---|:-:|
| 1 | F25 · M25 · M50 ×2 | 4 |
| 2 | F60+M65 · F65+F75 · F65+M35 | 3 |
| 3 | F35+M10+M20 · F55+M25+M65 | 2 |
| 4 | F15+F45+M25+M50 | 1 |
##BodyText: 4 {class=cite}
$H_r$, North-West: F75 alone 7.1% · F70 alone 2.7% · F75+M75 2.1% (top 3 of {{d.shapes.hmix_types_nw:,d}} types). This tract has none: the target holds for the sum over the macroregion.

<!~~ notes: b_t is what ISTAT tells us: 20 residents by age and sex, 10 dwellings by size, nothing about who lives
with whom. The solver chooses x_t; each household type is a column of C. Adding up the ten households gives back
the census row exactly, and x_t is integer. Many solutions satisfy it, so the choice is steered by H_r. The most
common household of the North-West, a woman over 75 alone, is not in this tract: the target holds for the sum. ~~> ~~>
-->

<!-- --- -->

<!-- #BodySlide: Tiers
##Section: Method
##Name: Implementation
##SlideTop: Methodology · one tract at a time
##SlideTitle: A ladder of three integer programs, then simulated annealing

##BodyText: 1,1:,1 {class=eq}
$$\min \sum_i \lvert x_i + p_i - h_i \rvert \quad \text{s.t.} \quad C x = b_t$$
##BodyText: 1,1:,2 {class=cite}
$h$: target counts $N_r H_r$ · $p$: households already placed in the other tracts of the macroregion
##PopUpCard: 2,1,3 {class=top}
###Kicker: Tier 1
###Title: Sample the domain
###Text: ≤ 500 types drawn by residual: a small polytope, a fast solve.
##PopUpCard: 3,2,3 {class=top steel}
###Kicker: Tier 2
###Title: Full domain
###Text: All the types of the macroregion: slower, nothing left out.
##PopUpCard: 4,3,3 {class=top orange}
###Kicker: Tier 3
###Title: Break the hard constraints
###Text: Slacks $e$ at a cost $\lambda \lVert e \rVert_1$: always a solution.
##PopUpCard: 5,4,3 {class=top red}
###Kicker: Thermalize
###Title: Simulated annealing
###Text: Sweep tracts in random order, re-solve, accept with $\min(1, e^{-\Delta/T})$, cool $T$.
-->
<!-- --- -->

#BodySlide: Provenance
##Section: Data
##Name: Provenance
##SlideTop: Data · from raw data to agents
##SlideTitle: Data sources

##Table: prov 1 {class=tight}
| raw data | preprocessed table | how the population uses it | 
|---|---|:-:|
| ISTAT census 2021, tract tables | tract counts $b_t$: 2 sexes × 16 classes; dwellings 1–6+ | $C x_t = b_t$, tract by tract |
| ISTAT household microdata 2001 | household mix $H_r$, per macroregion | loss lowered by annealing |
| ISTAT POSAS 2021 | age pyramid per municipality and sex | integer age inside the class |
| ISTAT labour 2022 | condition; sector, per municipality | one draw per agent |
| ISTAT commuting 2011 → 2022 borders | P(destination given origin, activity) | one draw per agent |
| ISTAT local units 2011, MIUR schools 2023/24 | buildings with a capacity | ∝ capacity (a weight, not a cap) |
| shift templates | shifts per ATECO section | uniform among the shifts |
<!-- ##BodyText: 2 {class=cite}
Hard: matched exactly. Soft: approached, by a loss (Stage 1) or in expectation (Stage 2). After Stage 1 no constraint links two agents, so Stage 2 needs no optimization. -->

<!-- notes: Where every number comes from. Stage 1 is the reconciliation we have seen: tract counts are hard, the
household mix is soft. Stage 2 attaches the rest feature by feature, each from its own source, with one weighted
draw per agent: integer age, household type, condition, sector or school, destination, building, schedule. -->

---

<!-- #BodySlide: DataStage1
##Section: Data
##Name: Stage 1 tables
##SlideTop: Data · preprocessed tables, Stage 1 · `census_tracts_preprocessed.parquet`, `household_config_siesta.csv`
##SlideTitle: What the solver reads: tract counts and the household mix

##Table: ct 1 {from=d.census, class=mini mono}
###Caption: $b_t$ around the Turin tract: {{d.shapes.census.rows:,d}} tracts × {{d.shapes.census.cols}} columns (M01…M16, F01…F16, dwellings 1…6+, status). Shown: a few of them.
##Table: hm 2 {from=d.hmix, class=mini mono}
###Caption: $H_r$, North-West, the five most common of {{d.shapes.hmix_types_nw:,d}} configurations ({{d.shapes.hmix.rows:,d}} over the five macroregions). F16 = woman aged 75+.

<!-- notes: These are the actual dataframes. One row per tract, 32 person cells and 6 dwelling cells, and a
status: valid tracts go to the solver; trivial ones are forced; tracts with residents and no dwellings cannot host
households. The household mix: one row per configuration and macroregion, its probability given the macroregion.
The top row is the 7.1% we have seen: a woman over 75 alone. -->

--- -->

#BodySlide: DataPeople
##Section: Data
##Name: Stage 2 · people
##SlideTop: Data · preprocessed tables, Stage 2 · who each agent is
##SlideTitle: Age, professional condition and work sector: one table each

##Column: L 1 {style=gap:14px}
##Table: ag 2 {from=d.age, class=mini mono}
###Caption: POSAS pyramid, Turin, women 25–29 ({{d.shapes.age.rows:,d}} rows)
##Column: R 1.25 {style=gap:14px}
##Table: pc 3 {from=d.cond, class=mini mono}
###Caption: Professional condition, Turin ({{d.shapes.cond.rows:,d}} rows; sex 0 = male)
##Table: ws 4 {from=d.sector, class=mini mono}
###Caption: Sector of workers, Turin ({{d.shapes.sector.rows:,d}} rows);\
ms_01 agriculture, ms_02 industry, ms_03 trade, ms_04 transport and storage, ms_05 finance and insurance, ms_06 public administration, education, health

---

#BodySlide: DataPlaces
##Section: Data
##Name: Stage 2 · places
##SlideTop: Data · preprocessed tables, Stage 2 · where and when
##SlideTitle: Destination, building and shift: one table each

##Column: L 1.35 {style=gap:14px}
##Table: od 1 {from=d.od, class=mini mono}
###Caption: commuting from Turin, sector ms_06 ({{d.shapes.od.rows:,d}} routes)
##Table: bd 2 {from=d.bld, class=mini mono}
###Caption: buildings in Turin by capacity ({{d.shapes.bld.rows:,d}} rows)
##Column: R 1 {style=gap:14px}
##Table: sc 3 {from=d.sched, class=mini mono}
###Caption: weekday shifts by ATECO section of the building ({{d.shapes.sched.rows}} types; weekend shifts in three more columns)

---

#BodySlide: Dag
##Section: Data
##Name: The DAG
##SlideTop: Data · SIESTA's conditioning DAG · `siesta_dag.canvas`
##SlideTitle: Each feature is drawn given the ones before it

##Plot: dag 1 {kind=flowchart, from=d.dag, width=1400, font=34}
##BodyText: 2 {class=cite}
**Blue**: fixed by Stage 1 (integer program + annealing). **Grey**: read off, no randomness. **Red**: one draw from the named table, given the parents.

<!-- notes: This is the whole Stage 2 in one picture. The roots come from the optimization: a household
composition in a tract. Sex and age class are read off the composition, the municipality off the tract. Then
every red node is one draw from one table, given its parents: integer age from the municipal pyramid; condition
given municipality, sex and age band; sector for workers, school level from age for students; destination given
origin and activity; building in proportion to capacity; and the shift from the building's sector. A DAG tells
us exactly which conditional distribution each table should reproduce: that is what we check next. -->

---

#BodySlide: Output
##Section: Data
##Name: The output
##SlideTop: Data · the synthetic population · `001_synth_pop.parquet`
##SlideTitle: Tract 3037 after both stages: {{d.pop_tract_agents}} agents in their households

##Table: pop 1 {from=d.pop, class=mini mono}
###Caption: First rows of the tract ({{d.shapes.pop.rows:,d}} agents in the province of Turin; {{v.n_agents:,d}} in Italy, {{v.n_files}} files). Building = home tract for agents with no main activity.

---

<!-- #BodySlide: VOverview
##Section: Validation
##Name: Every source
##SlideTop: Validation · every table the pipeline read, against the population
##SlideTitle: Each soft link is as close as drawing from the table itself would be

##Table: vt 1 {from=v.table, class=tight}
###Reveal: rows
##BodyText: 12 {class=cite}
TV = ½ Σ |synthetic − expected| / agents: the share of agents in the "wrong" category, conditioning on the DAG's parents. TV if drawn exactly: the same for a population drawn from the table itself (binomial noise), the floor no soft link can beat. -->

<!-- notes: One row per table the pipeline read, the Dynamo report applied to SIESTA. For hard links the measure is
how many tracts are exact. For soft links, r is misleading: a small municipality has few agents and its shares are
noisy even if the draw is perfect. So I compare the total variation with the total variation of a population drawn
exactly from the table: the floor. Every Stage 2 link sits on its floor. Two stand out: the household mix, far
above its floor, and buildings, a bit above. Next slides. -->

<!-- --- -->

<!-- #BodySlide: VCensus
##Section: Validation
##Name: Hard · census
##SlideTop: Validation · hard link · ISTAT census tracts 2021
##SlideTitle: {{d.n.valid_exact:.1%}} of solvable tracts match every count exactly

##Column: L 1.25
##Table: st 1 {from=d.status, class=tight}
###Caption: All {{d.n.tracts:,d}} tracts, by the status the solver gave them
##Column: R 0.75 {style=gap:22px}
##BodyText: 2 {class=stat}
**{{d.n.gap_hostable_rel:+.2%}}**
agents vs residents of tracts that have dwellings ({{d.n.gap_hostable:+,d}})
##BodyText: 3 {class=stat}
**{{d.n.no_home:,d}}**
residents in {{d.n.no_home_tracts:,d}} tracts with no dwelling or a fictitious code: no household can host them
##BodyText: 4 {class=cite}
The other {{d.n.valid_inexact:,d}} valid tracts reached Tier 3: the slack is the smallest violation.

<!-- notes: The hard link. Valid tracts are matched exactly in 97% of cases; trivial tracts always. The
population is 16 thousand agents short of the census residents of tracts that can host households, 0.03%. The
residents of tracts with no dwellings or a fictitious code, 173 thousand, cannot be placed in any household: that
gives the 0.3% gap with the raw census total. -->

--- -->
---
#MainSlide: ValKick
##Top: Seminar · ISI Foundation
##Title:
Validation

---

#BodySlide: VSizes
##Section: Validation
##Name: Hard · sizes, ages
##SlideTop: Validation · hard link · ISTAT census tracts 2021, summed nationally
##SlideTitle: Age structure and household sizes match nationally

##Column: L 1.3
##LoadImage: assets/img/res_age_household.png 1 {class=fit}
###Alt: Age-pyramid relative error by sex, total error by sex, household size distribution real vs synthetic
##Column: R 0.7 {style=gap:20px}
##BodyText: 2 {class=stat}
**{{d.n.gap_hostable_rel:+.2%}}**
agents vs residents of tracts that have dwellings ({{d.n.gap_hostable:+,d}})
##BodyText: 3 {class=stat}
**{{v.dwellings.rel_total:+.2%}}**
households vs census dwellings ({{v.dwellings.households_synth:,d}})
##BodyText: 4 {class=stat}
**{{v.census.r_cells:.4f}}**
Pearson r over {{v.census.cells:,d}} (tract, sex, age class) cells

---

#BodySlide: VMix
##Section: Validation
##Name: Soft · household mix
##SlideTop: Validation · soft link · ISTAT household microdata 2001, per macroregion
##SlideTitle: Annealing pulls the mix onto the microdata, as far as the census allows

##Column: L 1
##LoadImage: assets/img/res_hhmix_before.png 1 {class=fit-s}
###Caption: Before annealing: each tract solved on its own
##Column: M 1
##LoadImage: assets/img/res_hhmix_after.png 2 {class=fit-s}
###Caption: After annealing
##Column: R 0.75 {style=gap:18px}
##BodyText: 3 {class=stat}
**{{v.household_mix.tv:.0%}}**
TV of the mix (floor {{v.household_mix.tv_floor:.1%}}, r = {{v.household_mix.r:.3f}})
##PopUpCard: tv 4 {anim=zoom, class=tv-pop}
###Kicker: Total variation
###Text:
$$\mathrm{TV} = \sum_r \frac{n_r}{N}\;\frac{1}{2}\sum_c \bigl|\,\hat q_{c\mid r} - H_{c\mid r}\bigr|$$
$\hat q_{c\mid r}$: synthetic fraction of configuration $c$ in macroregion $r$;\
$H_{c\mid r}$: the microdata target;\
$n_r$: synthetic households in macroregion $r$; $N = \sum_r n_r$: all synthetic households.

The share of households that would need another configuration.\
**Sampling noise floor**: the TV of a population drawn exactly from $H_r$.

<!-- notes: The soft objective. Ranked by frequency in the microdata, the curves show the share of households at
that rank or beyond. Before annealing, 8% of households use configurations that never appear in the microdata;
after, 0.02%. But the mix is far from exact: a quarter of the households would need another configuration to
match H_r. That is the price of hard: the 2021 tract counts win over a 2001 mix whenever they disagree. The tract
counts are identical before and after: annealing only changes which households fill them. -->

---

#BodySlide: VPeople
##Section: Validation
##Name: Soft · who
##SlideTop: Validation · soft links · household type, age, condition, sector
##SlideTitle: Who each agent is

##Column: L 1.25
##LoadImage: assets/validation/household_type.png 1,1,1 {class=fit-xs}
##LoadImage: assets/validation/age.png 1,2,1 {class=fit-xs}
##LoadImage: assets/validation/condition.png 1,1,2 {class=fit-xs}
##LoadImage: assets/validation/sector.png 1,2,2 {class=fit-xs}
##Column: R 0.75 {style=align-self:center}
##Table: vp 2 {class=mini}
| | TV | floor | r |
|---|--:|--:|--:|
| household type given composition | {{v.household_type.tv:.2%}} | {{v.household_type.tv_floor:.2%}} | {{v.household_type.r:.3f}} |
| integer age given municipality, sex, class | {{v.age.tv:.2%}} | {{v.age.tv_floor:.2%}} | {{v.age.r:.3f}} |
| professional condition given municipality, sex, band | {{v.condition.tv:.2%}} | {{v.condition.tv_floor:.2%}} | {{v.condition.r:.3f}} |
| sector given municipality, sex | {{v.sector.tv:.2%}} | {{v.sector.tv_floor:.2%}} | {{v.sector.r:.3f}} |
###Caption: One dot per (group, category): the table's probability against the synthetic share. Zero synthetic counts sit on the bottom edge.

<!-- notes: Each panel: one dot per (group, category), the table's probability against the synthetic share; zero
synthetic counts sit on the bottom edge. Age has the lowest r, 0.85, yet its TV equals the floor: a municipality
of a few hundred people cannot reproduce a single-year pyramid, and a perfect draw would not either. -->

---

#BodySlide: VPlaces
##Section: Validation
##Name: Soft · where
##SlideTop: Validation · soft links · destination, building, shift
##SlideTitle: Where each agent goes

##Column: L 1
##LoadImage: assets/img/res_od.png 1 {class=fit-s}
###Caption: Commuting probability, mean per log bin with its 95% band (ISTAT 2011)
##Column: M 1
##LoadImage: assets/validation/building.png 2 {class=fit-s}
###Caption: Building share vs capacity share, per (destination, activity)
##Column: R 0.8 {style=gap:16px}
##BodyText: 3 {class=stat}
**{{v.od.tv:.1%}}**
TV of destinations (floor {{v.od.tv_floor:.1%}}); staying home {{v.od.self_share_synth:.1%}} vs {{v.od.self_share_truth:.1%}}
<!-- ##BodyText: 4 {class=stat}
**{{v.building.outside:.1%}}**
of agents in a building of another type: no school of that level in the destination, so any building there
##BodyText: 5 {class=cite}
{{v.building.over_capacity_share:.0%}} of buildings receive more agents than their capacity: a weight, not a cap. Shifts: TV {{v.schedule.tv:.2%}} (floor {{v.schedule.tv_floor:.2%}}). -->

<!-- notes: Commuting: the probability of each destination from each origin, what drives spatial spreading in
epidemic models, follows the census OD across five orders of magnitude; TV is at the floor. Buildings: slightly
above the floor, and the reason is in the code: when the destination municipality has no school of the right
level, mostly high schools, the student goes to any building there, 1% of active agents. And capacity is a
weight: 38% of buildings receive more agents than their capacity. Shifts are uniform, and they are. -->

---

#BodySlide: VSpace
##Section: Validation
##Name: Space
##SlideTop: Validation · hard link, seen on a map · ISTAT 2021 census tracts
##SlideTitle: Population counts hold from provinces down to tracts

##Column: L 1.35
##LoadImage: assets/img/res_spatial.png 1 {class=fit}
###Alt: Relative population error by province, Rome tracts inset, scatter of tract populations
##Column: R 0.65 {style=gap:22px}
##BodyText: 2 {class=stat}
**0.99995**
Pearson r over 13,623 Rome tracts
##BodyText: 3 {class=stat}
**≤ 0.13%**
error in every province (median −0.03%)

---

#BodySlide: VContacts
##Section: Validation
##Name: External check
##SlideTop: Validation · external check · data the pipeline never saw
##SlideTitle: Household co-presence agrees with four contact studies

##Column: L 1
##LoadImage: assets/img/res_contacts.png 1 {class=fit-s}
###Caption: 6 age classes: r = 0.97 Prem 2017, 0.94 Mistry 2021, 0.89 Polymod, 0.79 Prem 2021
##Column: R 1.25
##LoadImage: assets/img/res_contacts_5y.png 2 {class=fit-s}
###Caption: 16 classes, 256 cells: r = 0.80 Prem 2017, 0.76 Polymod, 0.74 Mistry, 0.61 Prem 2021
##Band:
##BodyText: 3 {class=cite}
No contact rule added: co-presence only. Matrices normalized by their mean. The references disagree with each other as much as with us.

<!-- --- -->

<!-- #BodySlide: VSettings
##Section: Validation
##Name: Settings
##SlideTop: Validation · external check · co-presence in schools, universities and workplaces
##SlideTitle: Schools mix ages like the surveys; workplaces mix them at random

##Column: L 1
##LoadImage: assets/img/res_contacts_school.png 1 {class=fit-s}
###Caption: **School** · r = {{sc.school.r_prem2017:.2f}} Prem 2017, {{sc.school.r_mistry2021:.2f}} Mistry 2021. Pupils of the same age meet, as in the surveys; every adult in the building meets every pupil.
##Column: M 1
##LoadImage: assets/img/res_contacts_work.png 2 {class=fit-s}
###Caption: **Work** · r = {{sc.work.r_prem2017:.2f}} Prem 2017, {{sc.work.r_mistry2021:.2f}} Mistry 2021. Nothing ties a workplace to age: every row is the same; {{sc.workers.ge75:.1%}} of workers are 75 or older.
##Column: R 0.5
##LoadImage: assets/img/res_contacts_university.png 3 {class=fit-s}
###Caption: **University** · no reference survey; {{sc.university_students.ge30:.0%}} of students are 30 or older.
##Band:
##BodyText: 4 {class=cite}
Co-presence: everyone in the same building, no classes or teams. Schools get the age structure from who attends them; work would need an age-dependent assignment of workplaces. -->

<!-- notes: The same check in the other settings. A building is a school, a university or a workplace by who goes
there; teachers count in their school. Schools: the diagonal blocks of pupils come out right without any contact rule,
because each school level takes one age range. The adult rows are flat: in a building every adult meets every pupil,
while the surveys see teachers meeting their class. Workplaces: workers get a sector and a building independently of
age, so co-workers' ages are a random draw and every row looks the same. That is a limit of the pipeline, not of the
data: assigning workplaces by age would fix it. -->

---

#MainSlide: ABMKick
##Top: Seminar · ISI Foundation
##Title:
Future work: Agent‑Based Model
##Subtitle:
A proof‑of‑concept downstream task

---

#BodySlide: M2a
##Section: Use
##Name: Model 2a
##SlideTop: Application · an agent-based model of Rome on the synthetic population · `abm`
##SlideTitle: Proofs of concept

##Column: L 1.15
##PopUpCard: 1,1,1 {class=small-text}
###Kicker: The problem
###Text: How does a behavior change an epidemic?\
For example, heat changes what people do: they drop outings, stay home or go to a climate shelter, and their contacts move with them.
##PopUpCard: 2,2,1 {class=orange small-text}
###Kicker: Why do they unlock?
###Text: Exposure of the agents **connected to their activity**.
##PopUpCard: 3,1,2 {class=red small-text}
###Kicker: What we will do
###Text: **{{m.n_agents:,d}}** SIESTA agents in the province of Rome, 30‑minute steps, contacts within the same building. Models of growing behavioural detail, same seeds and $\beta$: any difference comes from behaviour.
##PopUpCard: 4,2,2 {class=steel small-text}
###Kicker: Households constrain agendas
###Text: Children under 10 never stay home alone; every agent rests at least 11 hours a day.
##Column: R 0.85
###BodyText: 5
**Models**:
	* Model 0: agents stay at home, commute, and carry out their main activity;
	* Model 1: agents sleep, have meals (also outside the home), go shopping in malls, and engage in leisure activities;
	* Model 2a: agents adjust their agendas when the temperature is too high.

##LoadImage: ../../abm/docs/presentations/model_2a_report_assets/m_curves.png 6 {class=fit-s}
###Caption: m = 1 up to 32.5 °C, then down (Renninger and Cabrera 2025): at May temperatures an outing is kept with probability 0.97–1.

<!-- notes: An application. The abm project runs an epidemic model on the synthetic population of the province of
Rome. Model 1 gives every agent a daily schedule; Model 2a adds temperature. The heatwave of May 2026: ten days
above the rule's anchor. Each outing is kept with a probability that depends on age, purpose and the UTCI at 16:00;
a removed outing removes the group. Same seed and same transmission rate as Model 1, so that the difference is
only the heat. -->

---

#BodySlide: Replay {class=compact}
##Section: Use
##Name: Replay
##SlideTop: Application

##Embed: app 1 {height=700, zoom=0.64}
###Src: assets/replay_embed.html

<!-- notes: The replay: on the left Model 1, on the right Model 2a, each the average of all simulations; the strip
under it is the UTCI per tick. On heat days, outing contacts become household contacts: people kept home meet their
family instead. The epidemic: three more infected out of a thousand, well inside the noise. At May temperatures
heat removes too few outings to matter; the large effects are expected from shelters and work suspensions. -->

---

<!-- #BodySlide: ItalyDay {class=dark compact}
##Section: Use
##Name: A day in Italy
##SlideTop: A day in synthetic Italy
##SlideTitle: {{v.n_agents:,d}} agents, each with a home, an activity and a daily commute

##Column: L 1.45
##Embed: video 1 {height=470}
###Src: assets/italy_day.html
###Caption: Blue: a municipality empties; red: it fills. Lines: flows of more than 50 agents; orange to university, green to work.
##Column: R 0.55 {style=gap:18px}
##BodyText:
Built from census tracts, local units, OD matrices and other ISTAT surveys, with OpenStreetMap buildings.
##BodyText:
Same format for Spain and France.
##BodyText:
**The preprint is out:** [arxiv.org/pdf/2610.21784](https://arxiv.org/pdf/2610.21784)
##LoadImage: assets/img/preprint_qr.png {style=max-width:180px}
###Alt: QR code linking to the preprint -->

<!-- --- -->
#BodySlide: Lim
##Section: Limitations
##Name: Lims
##SlideTop: Limitations
##SlideTitle: Three limits, and what would lift them

##PopUpCard: lim1 1,1,1 {class=top}
###Kicker: Data vintages
###Title: The population is only as recent as its oldest source
###Text:
Household microdata from 2001 (a 2% sample), OD matrices from 2011, census counts from 2021.\
Next: switch to newer ISTAT releases as they come out.

##PopUpCard: lim2 2,1,2 {class=top orange}
###Kicker: Method
###Title: One greedy forward pass is not enough
###Text:
Each stage is fixed before the next one runs, so a later stage cannot correct an earlier one.\
Next: a method that generates the agents and adjusts the whole pipeline together.

##PopUpCard: lim3 3,1,3 {class=top red}
###Kicker: Computational cost
###Title: The household ILP is expensive
###Text:
Building the households of all 750k census tracts takes 1 + 13 days on a 2012 Xeon machine.\
Next: coarse-grain the problem before solving it.

---

#BodySlide: Close {class=dark}
##Section: Use
##Name: Takeaways
##SlideTop: Takeaways
##SlideTitle: What to remember

##BodyText: {class=serif}
Realism is relative to the data we choose, and to how well we reproduce them.
##Column: A 1
##PopUpCard: 2
###Kicker: Generation is reconciliation
###Text: Hard constraints vs soft targets
##BodyText: 5
**The preprint is out:** [arxiv.org/pdf/2610.21784](https://arxiv.org/pdf/2610.21784)
##LoadImage: 5 assets/img/preprint_qr.png {style=max-width:180px}
###Alt: QR code linking to the preprint
##Column: B 1
##PopUpCard: 3 {class=orange}
###Kicker: Check every source
###Text: Synthetic populations validated against the source.
<!-- ##Column: C 1
##PopUpCard: 4 {class=steel}
###Kicker: More nations to come
###Text: Sweden is coming soon -->
##Band:
##BodyText: 4 
Special thanks: Daniela Paolotti and Mattia Mazzoli.

---

#BodySlide: VScale
##Section: Validation
##Name: Scale
##SlideTop: Validation · performance · national run of 15 September 2026
##SlideTitle: Cost follows tracts, not people: about six solves per tract

##Column: L 1.1
##LoadImage: assets/img/res_scale.png 1 {class=fit-s}
###Caption: LP solve time per tract, by macroregion
##Column: R 1
##Table: perf 2 {class=mini}
| macroregion | tracts | solves | median | wall |
|---|--:|--:|--:|--:|
| North-West | 103,670 | 700 k | 0.52 s | 11.6 d |
| North-East | 94,741 | 638 k | 0.61 s | 10.1 d |
| Centre | 80,373 | 498 k | 0.71 s | 10.9 d |
| South | 78,523 | 480 k | 0.87 s | 14.0 d |
| Islands | 43,957 | 277 k | 0.49 s | 4.9 d |
| **Italy** | **401,264** | **2.59 M** | | **14.0 d** |
###Caption: 32 vCPU VM, 11 repetitions; parallel only across macroregions today. C + HiGHS.
