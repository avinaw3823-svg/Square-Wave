import streamlit as stm

stm.set_page_config(page_title="Sixth sem project", layout="wide")

localization_page = stm.Page("pages_code/localization.py", title="Wavefunction Localization", icon="📈")
uncertainty_page = stm.Page("pages_code/uncertainty.py", title="Uncertainty Principle", icon="📏")
born_page = stm.Page("pages_code/born_probability.py", title="Born Probability", icon="🎲")
superposition_page = stm.Page("pages_code/superposition_buildup.py", title="Superposition Build-Up", icon="🧩")

pg = stm.navigation([localization_page, uncertainty_page, born_page, superposition_page])
pg.run()