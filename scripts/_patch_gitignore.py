import pathlib
p = pathlib.Path('.gitignore')
t = p.read_text(encoding='utf-8')
NL = chr(10)
block = NL.join([
 '',
 '# ---------------------------------------------------------------- ml checkpoints',
 '# Training checkpoints are large binaries (adapter_model.safetensors alone is',
 '# ~100 MB, over GitHub' + chr(39) + 's file limit) and are regenerable, so they are',
 '# never pushed. The runnable model artifacts under docs/metrics/ stay tracked.',
 'src/improved_model_3/checkpoint-*/',
 '**/checkpoint-*/',
 '*.safetensors',
 '*.pt',
 '*.pth',
 'optimizer.pt',
 'scheduler.pt',
 '',
 '# ---------------------------------------------------------------- runtime logs',
 '# Application and training logs are runtime output (and may contain masked',
 '# complaint text), not source. Keep them out of the repo.',
 'logs/',
 '*.log',
 '',
])
# avoid duplicating if re-run
if 'ml checkpoints' not in t:
    t = t.rstrip(NL) + NL + block
p.write_text(t, encoding='utf-8')
print('gitignore updated')
