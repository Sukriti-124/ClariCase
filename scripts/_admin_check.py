import sys, tomllib, pathlib
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8',errors='replace')

# Build a secrets-like mapping from secrets.toml (same keys st.secrets exposes).
raw = tomllib.loads(pathlib.Path('.streamlit/secrets.toml').read_text(encoding='utf-8'))

from src.app.storage import make_store
from src.app import eda

store = make_store(raw)
print('store:', type(store).__name__, '| persistent:', store.persistent)
rows = store.fetch_recent()
print('rows fetched:', len(rows))
df = eda.to_frame(rows)
print('frame empty:', df.empty)
if not df.empty:
    k = eda.kpis(df)
    cov = eda.explanation_coverage(df)
    print('total:', k['total'], '| auto_rate: %.0f%%' % (k['auto_rate']*100),
          '| needs_review:', k['review'])
    print('explained: %d/%d  (ai-written: %d, standard: %d)' % (
        cov['with_explanation'], cov['total'], cov['ai_written'], cov['standard']))
    print('teams present:', sorted(df['team_name'].unique())[:8])
