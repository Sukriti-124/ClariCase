from src.explain.labels import load_tables
t = load_tables()
print('label source:', t.source, '| teams:', len(t.teams), '| issues:', len(t.issues))
# eda.team_names reads label_tables.json directly:
from src.app import eda
print('eda team_names count:', len(eda.team_names()))
