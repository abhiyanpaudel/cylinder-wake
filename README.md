# Cylinder wake

Why does the wake oscillate when the wind is steady?

A two-dimensional vorticity–streamfunction solver for flow past a stationary circular cylinder. Compare a decaying disturbance at Re = 26 with periodic shedding at Re = 100 and 140.

- [Notes and references](notes/cylinder.md) · ideal flow, wall vorticity and frequency checks
- [Python](python/cylinder_wake/) · solver and downstream probes
- [Notebook](notebooks/wake.ipynb) · measure the shedding period from the [saved traces](data/)

## Run

From the repository root with Python 3.10 or later

~~~sh
python -m pip install -e .
python -m unittest discover -s python/tests
python -m cylinder_wake 100 --fields
python python/export.py 100.npz 100.js
~~~

Choose 26, 100, 140 or coarse. The coarse case is a second calculation at Re = 100. Each run writes a CSV in the working directory. The optional fields file contains the last 24 simulation time units. The final command exports the display data for the website for runs 26, 100 and 140. Use the coarse case only for the frequency check.

To work with the notebook, install the optional dependencies. The saved traces can be used without running the solver.

~~~sh
python -m pip install -e '.[notebook]'
jupyter lab notebooks/wake.ipynb
~~~

The ideal cylinder comes from [potential-flow](https://github.com/abhiyanpaudel/potential-flow). The viscous solver and its output are new. See the [source credits](notes/cylinder.md#references) for the textbook comparisons, numerical method and benchmark.

## Use and attribution

These examples are intended for education and numerical experimentation. The [MIT License](LICENSE) covers the original code, including notebook code cells. Original notes, notebook text, illustrations and simulation data by Abhiyan Paudel are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party material retains its original terms.
