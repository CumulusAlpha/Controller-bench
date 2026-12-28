# MANO hand assets

These files are the MANO v1.2 model supplied for Controller-bench hand visualization.

- `models/MANO_LEFT.pkl` and `models/MANO_RIGHT.pkl` are the licensed MANO model files.
- `meshes/MANO_LEFT_neutral.obj` and `meshes/MANO_RIGHT_neutral.obj` are flat-mean neutral meshes in metres.

`scripts/vis_hoi.py` resolves `assets/mano/models` relative to the repository before checking external `H2R_MANO_ROOT` locations.
