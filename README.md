# Bi-MICI-anon

bicap.py
- choquet\_integral function - computes choquet integral given data and bicapacity
- Bicapacity class - defines a bicapacity and allows for querying/setting elements 
- BicapacityGenerator class - allows random generation of bicapacities using breadth-frist approach

bicap_evol.py
- BicapEvolutionaryTrain class - the evolutionary algorithm to learn a bi-capacity given labeled bags of data.
    - Params: "pop_size", "eta", "max_iter", "fitness_thresh"

utils.py
- misc utility functions
