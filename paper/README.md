# Figures

`make_figures.py` and `make_concept_figures.py` draw the figures of the paper
from the tables in `results/` and write them to `paper/figs/`:

```bash
python paper/make_figures.py
(cd paper && python make_concept_figures.py)
```

The platform figure uses two pictures of the chip that belong to IEEE and are
not stored here; `scripts/extract_hamsa_figures.sh` cuts them from your copy of
the article, and the figure is skipped without them.

The manuscript and its supplement will be added to this folder on publication.
