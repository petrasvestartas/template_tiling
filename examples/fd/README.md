# Force density examples

The force density method (Schek 1974; Linkwitz 2014, ch. 6) on the cable nets of the COMPAS FormFinder manual (https://blockresearchgroup.gitbook.io/compas-fofin: the Hypar and the Wave), one script per step, numbered in the
order they run. Each script is plain top to bottom, solves with `compas_fd.solvers.fd_numpy`, prints its force range and
shows the nets in compas_viewer with every edge coloured by its force (blue low, red high). The pictures are used in the
Form Finding chapter of the BRG-teaching CAS website.

```bash
pip install compas compas_fd compas_viewer
cd examples/fd
python 01_force_density_ratios.py         # the FormFinder Hypar, edge to net force density 5:1, 2:1, 1:1, 1:2 (Linkwitz Fig. 6.6)
python 02_loads.py                        # the Hypar with edge cables q x 5 under growing loads, saddle to dome (Linkwitz Fig. 6.7)
python 03_interpolated_force_densities.py # the FormFinder Wave on ten anchors: uniform q, edge loops q x 10, q interpolated from five values
```
