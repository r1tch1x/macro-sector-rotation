"""The six Streamlit pages (DESIGN.md §18.2).

Named `app_pages` rather than `pages` deliberately: a directory called `pages/`
next to `app.py` triggers Streamlit's filesystem-based navigation, which would
build a second, competing page list beside the one `app.py` declares.

Every module here is presentation. The rule they all obey is §18.1's — the
browser calls the model and never contains it. Loading goes through
`src/app_data.py`; the one computation any page performs on interaction is the
Scenario Lab's forward pass in `src/scenario_lab.py`, which §18.1 permits by
name.
"""
