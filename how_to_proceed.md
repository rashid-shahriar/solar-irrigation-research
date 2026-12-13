# How to proceed: solar irrigation and groundwater research

Based on [Plan (1).pdf](file:///home/rashid/personal/research/version-1/Plan%20(1).pdf). Today is **13 Dec 2026**. The Frontiers deadline is **15 Mar 2027**, so you have about **13 weeks** left.

> [!WARNING]
> **You are already about 5 days behind.** Phase 1 in the plan (literature review, data access, study-area choice) was due to finish on **8 Dec**. The groundwater data request is the slowest step and the one most likely to delay everything, so send it **this week**.

---

## 1. Problems to fix in the plan before you start

I checked the two most important references; both are real and say what the plan claims. While reading them, I found four problems that reviewers are likely to raise:

| # | Problem | Why it matters | What to do |
|---|---|---|---|
| 1 | **Zuffinetti et al. (2026) already model groundwater inside the pump simulation.** Their ML model predicts when the pump stops because the water table drops too low, and they cover the Indo-Gangetic Basin. | "Physics model + ML surrogate + groundwater" is **not new** on its own. | Define your contribution as: **Boro crop-water demand + an explicit abstraction limit + multiobjective sizing (PV, pump, tank) + dry/normal/wet robustness, for Barind**. State this precisely in the introduction. |
| 2 | **Is the ML surrogate actually needed?** Simulating one site for one season at daily steps takes milliseconds, so NSGA-II can run directly on the physics model. | Reviewers will ask why you added ML. | Either (a) make the surrogate necessary, using hourly steps × 30+ years × many scenarios × several sites, and **report the speed-up**, or (b) present the ML as an explainability/screening tool and compare it against direct optimization (Risk table, row 5 of the plan). |
| 3 | **The word "physics-guided" in the title.** An ML model trained on simulator output is a *surrogate*, not physics-guided ML. | Reviewers from the ML side may say the title overclaims. | Either add real physics guidance (for example, monotonic constraints such as more PV never giving less flow, physics-derived input features, or a penalty for breaking the water balance) or change the title to "physics-based simulation with an explainable ML surrogate". |
| 4 | **Daily vs. hourly solar data.** A solar pump only runs above a minimum power level, so daily totals of sunlight hide when it actually starts and stops. | Daily data will make pumped volume look higher than it really is. | Use **hourly** NASA POWER irradiance for the pump model. Daily data is fine for crop-water demand. |

> [!IMPORTANT]
> **How to frame the results:** Alam et al. (2025) found **no significant difference** in water use between solar and diesel Boro plots under Bangladesh's fee-for-service model, and little regional aquifer impact *for now*. Present your paper as **"designing systems so that future expansion stays within groundwater limits"**, not "solar pumps harm or save groundwater".

---

## 2. This week (13–20 Dec): the go/no-go checks

Do these in parallel and split them between the two researchers:

**Mechanical Engineering graduate**
- [ ] Read Refs 1, 2 and 4 in full and take notes on their methods, inputs and limitations.
- [ ] **Send formal data requests to BMDA and BWDB** (and IWM) for groundwater-level records from monitoring wells in one upazila. Get a supervisor or university letter attached if you can.
- [ ] Collect Boro rice inputs: crop calendar, Kc by growth stage, water for puddling, percolation rate for Barind soils (sources: BRRI and FAO-56).
- [ ] Find 2–3 solar pump datasheets that include **performance curves** (for example Lorentz or Grundfos SQFlex, or the IDCOL/BMDA pump sizes used in Barind).

**CSE graduate**
- [ ] Set up a Git repo with the structure in §4.
- [ ] Download and run the **Zuffinetti code and data from Zenodo**. Reproduce one of their results.
- [ ] Write scripts to download data for one candidate site (for example Godagari, Rajshahi, or Porsha/Sapahar, Naogaon):
  - NASA POWER **hourly** (irradiance, temperature, wind) and **daily** (inputs for ET₀), 1995–2025
  - CHIRPS v3 daily rainfall for the same period
- [ ] Run a targeted literature search (Scopus or Google Scholar) for: `solar irrigation` AND `groundwater` AND (`NSGA` OR `multi-objective`) AND (`Bangladesh` OR `India` OR `rice`). Put the results in a table showing each paper's inputs, methods, groundwater handling and gap.

**Joint (by 20 Dec)**
- [ ] Fill in the go/no-go checklist from §15 of the plan.
- [ ] Write a **one-paragraph contribution statement** that clearly differs from Refs 1–4.
- [ ] Check the Frontiers topic page for an **abstract deadline** (many topics ask for an abstract earlier) and for the **publication fee**, and confirm who will pay it or whether you qualify for a waiver.

> [!TIP]
> **If groundwater data has not arrived by about 10 Jan,** don't wait. Switch to **low, medium and high scenarios** built from published Barind studies (water-table depth, drawdown, recharge from Ref 5 and others) and describe the paper as a *scenario-based design assessment*. You can add real data later if it arrives.

---

## 3. Revised timeline (starting today)

| Period | Work | Done when… |
|---|---|---|
| 13–20 Dec | Go/no-go checks, data requests, repo, literature table | Checklist completed, contribution paragraph written |
| 21 Dec – 5 Jan | Crop-water model: FAO-56 Penman-Monteith ET₀, Kc, effective rainfall, puddling and percolation | Boro irrigation demand matches CROPWAT and published Barind values within a reasonable range |
| 6 – 25 Jan | PV model (pvlib) + pump-curve model + tank water balance + groundwater constraint | Benchmarked against Zuffinetti's model and against datasheet output |
| 26 Jan – 8 Feb | Simulation dataset (Latin hypercube sampling) + surrogate (RF, XGBoost) + SHAP | Errors measured on held-out runs, speed-up reported |
| 9 – 20 Feb | NSGA-II in pymoo: cost / unmet demand / abstraction | Pareto front compared with conventional sizing |
| 21 Feb – 1 Mar | Dry, normal and wet years, groundwater scenarios, Sobol sensitivity | Robustness figures finished |
| 2 – 12 Mar | Manuscript (write Methods *as you go* from January) | Full draft reviewed internally |
| 13 – 14 Mar | Formatting, data/code availability statement, submission | Submitted |

---

## 4. Suggested project layout

```
version-1/
├── data/
│   ├── raw/            # NASA POWER, CHIRPS, datasheets (never edit)
│   └── processed/
├── src/
│   ├── climate.py      # download + clean
│   ├── cropwater.py    # ET0, ETc, effective rain, Boro demand
│   ├── pv.py           # pvlib array output (hourly)
│   ├── pump.py         # pump curve, TDH, efficiency, flow
│   ├── storage.py      # tank balance, overflow, unmet demand
│   ├── groundwater.py  # abstraction limit / drawdown scenarios
│   ├── simulate.py     # couples everything for one design + one year
│   ├── surrogate.py    # RF / XGBoost / SHAP
│   └── optimize.py     # pymoo NSGA-II
├── notebooks/          # exploration only
├── configs/            # site, crop, cost and scenario parameters (YAML)
├── docs/               # literature table, data inventory, assumptions log
└── paper/
```

Keep an **assumptions log** in `docs/` from the first day. Every number you take from the literature, such as a Kc value, percolation rate or cost per kWp, should be recorded with its source. Reviewers will check these.

---

## 5. The first technical milestone

As the plan says, the first milestone is **not** an ML model. It is:

> A single function `simulate(design, year, site, gw_scenario)` that returns seasonal water delivered, unmet Boro demand, abstraction, energy used and cost, and that produces believable numbers for one site in one year.

Once that function works, the surrogate, optimization and robustness steps are mostly routine engineering.
