# HOBLI VisionOS — Streamlit build

Role-based inventory intelligence for House of Branded Lifestyle Inc
(Vision Express / Eye Society / Sunglass Gallery), rebuilt as a Streamlit app.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`. Pick a role on the landing screen; use
"← Switch role" in the sidebar to go back.

## What's real vs. illustrative

Every number on Sales Associate, Optometrist/Doctor, Lab Technician, Store
Manager, Area Manager, and the Operations / Merchandising / Finance /
Analytics / CEO summary tabs under Head Office is computed from the actual
10,000-row synthetic HOBLI dataset and the trained demand model's metrics
(embedded directly in `app.py`, no external file needed).

The Marketing (Vision Circle loyalty), HR, and most of the Medical tab under
Head Office have no source data in this dataset. They're built as working
shells, clearly flagged in the app, so the module has a place in the
platform once a CRM/loyalty export, HRIS, or clinical/EMR feed is connected.

## Notes for a production build

- The dataset is synthetic (see `HOBLI_generate_training_data.py` from the
  original project files). Retrain the demand model on a real POS/ERP
  extract before any reorder, staffing, or pricing number here drives a
  live decision.
- The Store Manager tab's CSV upload expects columns matching the original
  HOBLI inventory template: Category, Brand Tier, Store Banner, Location
  Tier, Price (PHP), Units Stocked (start of period), Units Sold (period).
- Tested with `streamlit.testing.v1.AppTest` across all six roles and every
  Head Office tab, including button clicks on both AI-reorder calculators,
  before delivery — no uncaught exceptions.
