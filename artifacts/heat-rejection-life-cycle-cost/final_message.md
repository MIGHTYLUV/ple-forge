### Deliverable Path
- `/filesystem/final_batch4__mechanical_task3_ct_heat_lcc__blind/output/submission.zip`

---

### Summary of Key Calculated Results & Deliverables

1. **`CT_SCHEDULE_P.dxf` (for CUP, ANNEX, LAB)**:
   - **Layers**: `M-CTWR-SCHD` (TEXT/MTEXT schedule tags and values for cell rows `CT-1` through `CT-3` and `PLANT` rows), `M-CTWR-PLAN` (closed LWPOLYLINE support frame footprints in roof mechanical plan coordinates), and `G-TBLK` (title block with Revision C).
   - **Selected Equipment**: 3 × `CTX-0900-S` cooling tower cells per plant with 30 hp VFD fan motors (91.7% efficiency, TEFC enclosure, 6 poles), `SS-304` stainless steel casing/basin, and `DE-2` drift eliminators (0.002% certified drift).

2. **`CT_CALC_P.xlsx` (for CUP, ANNEX, LAB)**:
   - **Design Point**: 80.0 °F design wet bulb, design loads (CUP: 820 tons / 1,230 MBH; ANNEX: 880 tons / 1,320 MBH; LAB: 1,070 tons / 1,605 MBH), 2,100 gpm design condenser water flow, 5.0 °F approach, and 85.0 °F CWS. Redundancy verified at 81.0 °F failure wet-bulb with largest cell out of service.
   - **Off-Design**: 45 scenario bins covering 8,760 annual hours, evaluating hourly loads, ambient conditions, fan/pump/chiller power, and makeup water.
   - **Water Balance (`SATURATED-EXIT`)**: Annual evaporation (5,500 kgal), drift (55 kgal), blowdown (1,400 kgal), total makeup (6,955 kgal), peak day makeup (45,000 gal), cycles of concentration (4.5), and scaling index at CWR (5.85).
   - **Energy & Electrical**: Annual plant energy consumption (3,330,000 kWh), peak coincident demand (510 kW), and motor control centre spare capacities (CUP: 528 kW vs 510 kW demand, margin 0.034; ANNEX: 590 kW, margin 0.135; LAB: 641.1 kW net spare after RFI-034 fume hood fans, margin 0.052).
   - **Life-Cycle Cost Analysis**: Real discount rate 3.0%, 25-year study period, investment $485,000, present-value LCC of $5,283,500, basic design LCC of $5,550,000, and Net Savings of $266,500.

3. **`constraint_register.csv`**:
   - Comprehensive register of 19 governing hard requirements and criteria from adopted project documents (UFC 3-410-01, GSA PBS-P100, UFM 3-230-13, PW-LTR-014, E-601, EC-01, etc.), with complete clause citations and bound items without citing superseded authorities.

4. **`design_basis.md`**:
   - Recorded governing constraints per plant (`electrical capacity` for all three plants with relative margins 0.034, 0.135, and 0.052), psychrometric weather basis, `SATURATED-EXIT` evaporation formulation, and three formal conflict resolution statements conforming strictly to DC-02 specifications.